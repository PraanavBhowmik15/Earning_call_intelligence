"""FastAPI backend for the Earnings Call Intelligence web app.

Endpoints:
    POST /api/analyze      — start an analysis job (URL or file path)
    GET  /api/stream/{id}  — SSE stream of live chunks + partial signals
    GET  /api/results/{id} — fetch the final signal JSON once done
    GET  /api/history      — list all completed analyses
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import TRANSCRIPTS_DIR, AUDIO_DIR
from src.utils.text_utils import Transcript, Turn, load_transcript_file
from src.rag.cross_quarter import CrossQuarterIndex
from src.rag.embeddings import Embedder
from src.signal.generator import SignalGenerator
from src.ingestion.audio_downloader import AudioDownloader
from src.ingestion.whisper_transcriber import WhisperTranscriber

app = FastAPI(title="Earnings Call Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── in-memory job store ────────────────────────────────────────────────────────
# { job_id: { status, queue, result, meta } }
_jobs: dict[str, dict[str, Any]] = {}

# persisted history (simple JSON file next to this module)
_HISTORY_FILE = Path(__file__).parent / "history.json"


def _load_history() -> list[dict]:
    if _HISTORY_FILE.exists():
        try:
            return json.loads(_HISTORY_FILE.read_text())
        except Exception:
            pass
    return []


def _save_history(entry: dict) -> None:
    history = _load_history()
    history.insert(0, entry)
    _HISTORY_FILE.write_text(json.dumps(history[:100], indent=2))


# ── Q&A section detection ──────────────────────────────────────────────────────
_QA_RE = re.compile(
    r"\b(question[s]?|Q&A|our next question|your question|please go ahead|at this time)\b",
    re.IGNORECASE,
)


def _build_turn(text: str, prior_section: str, turn_index: int) -> Turn:
    in_qa = prior_section == "qa"
    section = "qa" if in_qa or _QA_RE.search(text) else "prepared"
    q_ratio = text.count("?") / max(1, len(text.split(".")))
    role, name = ("ANALYST", "Analyst") if (section == "qa" and q_ratio > 0.3) else ("CEO", "Speaker")
    return Turn(speaker_role=role, speaker_name=name, section=section,
                text=text, turn_index=turn_index, paragraph_index=0)


# ── analysis worker (runs in a background thread) ─────────────────────────────
def _run_analysis(job_id: str, ticker: str, quarter: str,
                  audio_path: Path, run_llm: bool, q: Queue) -> None:
    def emit(event: dict) -> None:
        q.put(event)

    try:
        emit({"type": "status", "message": "Loading prior transcripts…"})
        embedder = Embedder()
        rag = CrossQuarterIndex(embedder=embedder)
        prior_files = sorted(TRANSCRIPTS_DIR.glob(f"{ticker}_*.txt"))
        for p in prior_files:
            rag.add_transcript(load_transcript_file(p))
        if prior_files:
            emit({"type": "status", "message": f"Loaded {len(prior_files)} prior quarter(s) for {ticker}."})

        transcriber = WhisperTranscriber()
        gen = SignalGenerator(rag_index=rag)
        live = Transcript(ticker=ticker, quarter=quarter)

        emit({"type": "status", "message": f"Streaming {audio_path.name} through Whisper…"})

        snapshot_every = 5
        for seg_num, seg in enumerate(
            transcriber.stream_transcribe(audio_path, chunk_seconds=30), 1
        ):
            text = seg.text.strip()
            if not text:
                continue

            prior_section = live.turns[-1].section if live.turns else "prepared"
            turn = _build_turn(text, prior_section, seg_num - 1)
            live.turns.append(turn)

            emit({
                "type": "chunk",
                "text": text,
                "start": seg.start_seconds,
                "end": seg.end_seconds,
                "section": turn.section,
                "role": turn.speaker_role,
            })

            if seg_num % snapshot_every == 0:
                sig = gen.partial(live, live.turns, run_llm=False)
                emit({"type": "snapshot", "signal": sig.to_dict()})

        if not live.turns:
            emit({"type": "error", "message": "No audio segments were transcribed."})
            _jobs[job_id]["status"] = "error"
            return

        emit({"type": "status", "message": "Running final analysis…"})
        final = gen.generate(live, run_llm=run_llm)
        result = final.to_dict()

        _jobs[job_id]["status"] = "done"
        _jobs[job_id]["result"] = result
        emit({"type": "done", "signal": result})

        _save_history({
            "job_id": job_id,
            "ticker": ticker,
            "quarter": quarter,
            "composite": result["composite"],
            "turns_seen": result["turns_seen"],
        })

    except Exception as exc:
        _jobs[job_id]["status"] = "error"
        emit({"type": "error", "message": str(exc)})


# ── request models ─────────────────────────────────────────────────────────────
class AnalyzeURLRequest(BaseModel):
    url: str
    ticker: str
    quarter: str = "LIVE"
    run_llm: bool = False


# ── routes ─────────────────────────────────────────────────────────────────────
@app.post("/api/analyze/url")
async def analyze_url(body: AnalyzeURLRequest):
    job_id = str(uuid.uuid4())
    q: Queue = Queue()
    _jobs[job_id] = {"status": "running", "queue": q, "result": None,
                     "ticker": body.ticker, "quarter": body.quarter}

    def _worker():
        try:
            q.put({"type": "status", "message": "Downloading audio…"})
            stem = f"{body.ticker.upper()}_{body.quarter}"
            downloader = AudioDownloader()
            audio_path = downloader.download(body.url, stem=stem)
            q.put({"type": "status", "message": f"Downloaded: {audio_path.name}"})
            _run_analysis(job_id, body.ticker.upper(), body.quarter, audio_path, body.run_llm, q)
        except Exception as exc:
            _jobs[job_id]["status"] = "error"
            q.put({"type": "error", "message": str(exc)})

    Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/analyze/file")
async def analyze_file(
    file: UploadFile = File(...),
    ticker: str = Form(...),
    quarter: str = Form("LIVE"),
    run_llm: bool = Form(False),
):
    job_id = str(uuid.uuid4())
    q: Queue = Queue()
    _jobs[job_id] = {"status": "running", "queue": q, "result": None,
                     "ticker": ticker.upper(), "quarter": quarter}

    # Save upload to data/audio/
    suffix = Path(file.filename or "upload.mp3").suffix
    audio_path = AUDIO_DIR / f"{ticker.upper()}_{quarter}{suffix}"
    audio_path.write_bytes(await file.read())

    Thread(
        target=_run_analysis,
        args=(job_id, ticker.upper(), quarter, audio_path, run_llm, q),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/stream/{job_id}")
async def stream(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_gen():
        q = _jobs[job_id]["queue"]
        while True:
            try:
                event = q.get_nowait()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ("done", "error"):
                    break
            except Empty:
                await asyncio.sleep(0.15)

    return StreamingResponse(event_gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/results/{job_id}")
async def results(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "running":
        raise HTTPException(status_code=202, detail="Analysis still running")
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail="Analysis failed")
    return job["result"]


@app.get("/api/history")
async def history():
    return _load_history()
