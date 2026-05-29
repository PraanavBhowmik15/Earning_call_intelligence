"""CLI entry point.

Usage:
    python main.py demo                         # run the end-to-end demo
    python main.py live --quarter Q4_2024       # streaming simulator
    python main.py score data/transcripts/NVDA_Q4_2024.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TRANSCRIPTS_DIR  # noqa: E402
from src.utils.text_utils import load_transcript_file, Transcript, Turn  # noqa: E402
from src.rag.cross_quarter import CrossQuarterIndex  # noqa: E402
from src.rag.embeddings import Embedder  # noqa: E402
from src.signal.generator import SignalGenerator  # noqa: E402


def cmd_transcribe(args) -> int:
    import re
    from rich.console import Console
    from src.ingestion.whisper_transcriber import WhisperTranscriber

    console = Console()
    ticker = args.ticker.upper()
    audio_path = Path(args.audio)

    if not audio_path.exists():
        console.print(f"[red]Audio file not found: {audio_path}[/red]")
        return 1

    # Load prior transcripts into the RAG index for cross-quarter context
    embedder = Embedder()
    rag = CrossQuarterIndex(embedder=embedder)
    prior_files = sorted(TRANSCRIPTS_DIR.glob(f"{ticker}_*.txt"))
    for p in prior_files:
        rag.add_transcript(load_transcript_file(p))
    if prior_files:
        console.print(f"Loaded {len(prior_files)} prior transcript(s) for {ticker}.")

    transcriber = WhisperTranscriber()
    gen = SignalGenerator(rag_index=rag)
    live = Transcript(ticker=ticker, quarter=args.quarter)

    console.print(
        f"Streaming [bold]{audio_path.name}[/bold] through Whisper "
        f"(chunk={args.chunk_seconds}s, snapshot every {args.snapshot_every} chunks)…"
    )

    # Once the Q&A section starts it doesn't revert
    _QA_RE = re.compile(
        r"\b(question[s]?|Q&A|our next question|your question|please go ahead|at this time)\b",
        re.IGNORECASE,
    )

    for seg_num, seg in enumerate(
        transcriber.stream_transcribe(audio_path, chunk_seconds=args.chunk_seconds), 1
    ):
        text = seg.text.strip()
        if not text:
            continue

        in_qa = bool(live.turns) and live.turns[-1].section == "qa"
        section = "qa" if in_qa or _QA_RE.search(text) else "prepared"

        # Coarse speaker heuristic: "?"-heavy chunks in Q&A are likely an analyst.
        # Without a diarization service we cannot do better than this.
        q_ratio = text.count("?") / max(1, len(text.split(".")))
        role, name = ("ANALYST", "Analyst") if (section == "qa" and q_ratio > 0.3) else ("CEO", "Speaker")

        live.turns.append(
            Turn(
                speaker_role=role,
                speaker_name=name,
                section=section,
                text=text,
                turn_index=seg_num - 1,
                paragraph_index=0,
            )
        )

        console.print(f"  [{seg.start_seconds:>6.0f}s] ({section:<8}) {text[:90]}")

        if seg_num % args.snapshot_every == 0:
            sig = gen.partial(live, live.turns, run_llm=False)
            console.print(
                f"\n[bold cyan]=== Snapshot @ chunk {seg_num} "
                f"(composite={sig.composite:+.3f}, turns={sig.turns_seen}) ===[/bold cyan]"
            )
            console.print(json.dumps(sig.to_dict(), indent=2))
            console.print()

    if not live.turns:
        console.print("[red]No audio segments transcribed.[/red]")
        return 1

    console.print("\n[bold green]=== Final Signal ===[/bold green]")
    final = gen.generate(live, run_llm=args.run_llm)
    print(json.dumps(final.to_dict(), indent=2))
    return 0


def cmd_url(args) -> int:
    from rich.console import Console
    from src.ingestion.audio_downloader import AudioDownloader

    console = Console()
    ticker = args.ticker.upper()
    stem = f"{ticker}_{args.quarter}"

    title = ""
    try:
        title = AudioDownloader().get_title(args.url)
    except Exception:
        pass
    if title:
        console.print(f"Found: [italic]{title}[/italic]")

    console.print(f"Downloading audio for [bold]{stem}[/bold]…")
    try:
        audio_path = AudioDownloader().download(args.url, stem=stem, force=args.force)
    except RuntimeError as exc:
        console.print(f"[red]Download failed: {exc}[/red]")
        return 1

    console.print(f"Saved → [green]{audio_path}[/green]\n")
    args.audio = str(audio_path)
    return cmd_transcribe(args)


def cmd_demo(args) -> int:
    import runpy
    runpy.run_path(str(Path(__file__).parent / "scripts" / "run_demo.py"), run_name="__main__")
    return 0


def cmd_live(args) -> int:
    import runpy
    sys.argv = ["simulate_live_call.py"]
    if args.ticker:
        sys.argv += ["--ticker", args.ticker]
    if args.quarter:
        sys.argv += ["--quarter", args.quarter]
    if args.delay:
        sys.argv += ["--delay", str(args.delay)]
    if args.run_llm:
        sys.argv += ["--run-llm"]
    runpy.run_path(str(Path(__file__).parent / "scripts" / "simulate_live_call.py"), run_name="__main__")
    return 0


def cmd_score(args) -> int:
    path = Path(args.transcript)
    target = load_transcript_file(path)
    embedder = Embedder()
    rag = CrossQuarterIndex(embedder=embedder)
    for p in sorted(TRANSCRIPTS_DIR.glob(f"{target.ticker}_*.txt")):
        if p.resolve() == path.resolve():
            continue
        if p.stem >= path.stem:
            continue
        rag.add_transcript(load_transcript_file(p))
    gen = SignalGenerator(rag_index=rag)
    sig = gen.generate(target, run_llm=not args.no_llm)
    print(json.dumps(sig.to_dict(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="earnings-call-intelligence")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_url = sub.add_parser("url", help="Download audio from a URL and score it live via Whisper")
    p_url.add_argument("url", help="YouTube or webcast URL")
    p_url.add_argument("--ticker", required=True, help="Ticker symbol, e.g. NVDA")
    p_url.add_argument("--quarter", default="LIVE", help="Quarter label, e.g. Q1_2025")
    p_url.add_argument("--chunk-seconds", type=int, default=30)
    p_url.add_argument("--snapshot-every", type=int, default=5)
    p_url.add_argument("--run-llm", action="store_true")
    p_url.add_argument("--force", action="store_true", help="Re-download even if the audio file already exists")
    p_url.set_defaults(func=cmd_url)

    p_tx = sub.add_parser("transcribe", help="Transcribe an audio file and score it live via Whisper")
    p_tx.add_argument("audio", help="Path to audio file (mp3, wav, m4a, …)")
    p_tx.add_argument("--ticker", required=True, help="Ticker symbol, e.g. NVDA")
    p_tx.add_argument("--quarter", default="LIVE", help="Quarter label, e.g. Q1_2025")
    p_tx.add_argument("--chunk-seconds", type=int, default=30, help="Whisper chunk size in seconds (default: 30)")
    p_tx.add_argument("--snapshot-every", type=int, default=5, help="Print partial signal every N chunks (default: 5)")
    p_tx.add_argument("--run-llm", action="store_true", help="Run LLM synthesis on the final signal")
    p_tx.set_defaults(func=cmd_transcribe)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo")
    p_demo.set_defaults(func=cmd_demo)

    p_live = sub.add_parser("live", help="Stream a stored transcript as a live call")
    p_live.add_argument("--ticker", default="NVDA")
    p_live.add_argument("--quarter", default=None)
    p_live.add_argument("--delay", type=float, default=0.0)
    p_live.add_argument("--run-llm", action="store_true")
    p_live.set_defaults(func=cmd_live)

    p_score = sub.add_parser("score", help="Score a single transcript and print JSON")
    p_score.add_argument("transcript", help="Path to a transcript .txt")
    p_score.add_argument("--no-llm", action="store_true")
    p_score.set_defaults(func=cmd_score)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
