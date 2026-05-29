"""Whisper API integration for live earnings call transcription.

Supports two modes:
    1) Batch — transcribe a full audio file in one call.
    2) Streaming-by-chunk — split a long file into N-second chunks and yield
       transcripts as they are produced (approximates real-time).

Requires OPENAI_API_KEY. Falls back gracefully with a clear error if the key
is missing. Audio chunking uses ffmpeg via subprocess; if ffmpeg is not
available we fall back to whole-file transcription.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from config import settings


@dataclass
class WhisperSegment:
    start_seconds: float
    end_seconds: float
    text: str


class WhisperTranscriber:
    """Thin wrapper over the OpenAI Whisper API.

    Uses the official `openai` client if available. Designed to work offline
    (no key present) for demos — `transcribe_file` will raise a clear error
    if called without an API key, but the rest of the pipeline can still run
    via the simulator.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_whisper_model
        self._client = None

    # ------------------------------------------------------------------ client
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Whisper transcription requires an OpenAI key. "
                "Use the LiveCallSimulator for offline demos."
            )
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("openai package not installed. Run `pip install openai`.") from e
        self._client = OpenAI(api_key=self.api_key)
        return self._client

    # --------------------------------------------------------------- transcribe
    def transcribe_file(self, audio_path: str | Path, language: str = "en") -> str:
        """Transcribe a whole audio file in one API call."""
        client = self._ensure_client()
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model=self.model,
                file=f,
                language=language,
                response_format="text",
            )
        return resp if isinstance(resp, str) else getattr(resp, "text", str(resp))

    def transcribe_file_segments(self, audio_path: str | Path) -> list[WhisperSegment]:
        """Transcribe and return timestamped segments (uses verbose_json)."""
        client = self._ensure_client()
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model=self.model,
                file=f,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        segments = getattr(resp, "segments", None) or resp.get("segments", [])  # type: ignore[union-attr]
        out: list[WhisperSegment] = []
        for s in segments:
            out.append(
                WhisperSegment(
                    start_seconds=float(s.get("start", 0)),
                    end_seconds=float(s.get("end", 0)),
                    text=str(s.get("text", "")).strip(),
                )
            )
        return out

    # --------------------------------------------------------- streaming helper
    def stream_transcribe(
        self,
        audio_path: str | Path,
        chunk_seconds: int = 30,
        overlap_seconds: int = 2,
    ) -> Iterator[WhisperSegment]:
        """Approximate a live transcript by slicing the file into chunks.

        Yields WhisperSegment objects one chunk at a time. Pushes each chunk to
        Whisper, records timing, and yields as soon as each chunk completes.

        Requires ffmpeg on PATH. If ffmpeg is missing, falls back to a single
        batch transcription yielded as one segment.
        """
        audio_path = Path(audio_path)
        if not self._has_ffmpeg():
            text = self.transcribe_file(audio_path)
            yield WhisperSegment(0.0, 0.0, text)
            return

        total = self._duration_seconds(audio_path)
        start = 0.0
        while start < total:
            end = min(start + chunk_seconds, total)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-ss", str(max(0.0, start - overlap_seconds)),
                        "-to", str(end),
                        "-i", str(audio_path),
                        "-ac", "1", "-ar", "16000",
                        str(tmp_path),
                    ],
                    check=True,
                )
                text = self.transcribe_file(tmp_path)
                yield WhisperSegment(start, end, text.strip())
            finally:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            start = end

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _has_ffmpeg() -> bool:
        try:
            subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
            return True
        except (FileNotFoundError, subprocess.CalledProcessError):
            return False

    @staticmethod
    def _duration_seconds(audio_path: Path) -> float:
        try:
            out = subprocess.check_output(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ]
            )
            return float(out.decode().strip())
        except Exception:
            return 0.0
