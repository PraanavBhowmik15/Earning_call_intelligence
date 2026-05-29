"""Live-call simulator.

Streams a stored transcript chunk-by-chunk with optional pacing to mimic a
real-time Whisper feed. Emits Turn objects so the rest of the pipeline can
process them incrementally (and generate intra-call signals).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

from src.utils.text_utils import Turn, Transcript, load_transcript_file


class LiveCallSimulator:
    """Stream a pre-recorded transcript as if it were a live call.

    Usage:
        sim = LiveCallSimulator(transcript_path)
        for turn in sim.stream(delay_per_turn=0.5):
            analyze(turn)
    """

    def __init__(self, transcript_path: str | Path) -> None:
        self.transcript_path = Path(transcript_path)
        self.transcript: Transcript = load_transcript_file(self.transcript_path)

    def stream(self, delay_per_turn: float = 0.0) -> Iterator[Turn]:
        """Yield each Turn in order. Optionally sleep between turns to simulate pacing."""
        for turn in self.transcript.turns:
            if delay_per_turn > 0:
                time.sleep(delay_per_turn)
            yield turn

    def stream_with_elapsed(self, delay_per_turn: float = 0.0) -> Iterator[tuple[float, Turn]]:
        """Yield (elapsed_seconds_since_start, turn)."""
        start = time.time()
        for turn in self.transcript.turns:
            if delay_per_turn > 0:
                time.sleep(delay_per_turn)
            yield time.time() - start, turn
