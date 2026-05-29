"""Cross-quarter semantic comparison.

Indexes every paragraph from prior quarters and, for each paragraph in the
current call, returns the closest prior-quarter analogue. This is how we
make tone shifts *explainable* — the pipeline can report "what mgmt said
this quarter: X; what they said last quarter: Y; cosine distance: 0.34."
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from src.utils.text_utils import Turn, Transcript, load_transcript_file
from .embeddings import Embedder
from .vector_store import VectorStore, VectorRecord


@dataclass
class CrossQuarterMatch:
    current_turn: Turn
    prior_turn_text: str
    prior_quarter: str
    similarity: float
    distance: float                   # 1 - similarity
    prior_speaker_role: str

    def to_dict(self) -> dict:
        return {
            "current_text": self.current_turn.text,
            "current_speaker": f"{self.current_turn.speaker_role}: {self.current_turn.speaker_name}",
            "prior_text": self.prior_turn_text,
            "prior_speaker_role": self.prior_speaker_role,
            "prior_quarter": self.prior_quarter,
            "similarity": round(self.similarity, 3),
            "distance": round(self.distance, 3),
        }


class CrossQuarterIndex:
    """Builds and queries an index of prior-quarter paragraphs."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.store = VectorStore(dim=self.embedder.dim)

    # --------------------------------------------------------------- indexing
    def add_transcript(self, transcript: Transcript) -> int:
        """Add all *management* turns from a prior-quarter transcript."""
        turns = [t for t in transcript.turns if t.is_mgmt]
        if not turns:
            return 0
        texts = [t.text for t in turns]
        vecs = self.embedder.encode(texts)
        records: list[VectorRecord] = []
        for i, t in enumerate(turns):
            rid = f"{transcript.ticker}|{transcript.quarter}|{t.turn_index}|{t.paragraph_index}"
            records.append(
                VectorRecord(
                    id=rid,
                    text=t.text,
                    vector=vecs[i],
                    metadata={
                        "ticker": transcript.ticker,
                        "quarter": transcript.quarter,
                        "speaker_role": t.speaker_role,
                        "speaker_name": t.speaker_name,
                        "section": t.section,
                    },
                )
            )
        self.store.add(records)
        return len(records)

    def add_transcript_files(self, paths: Iterable[str | Path]) -> int:
        total = 0
        for p in paths:
            total += self.add_transcript(load_transcript_file(p))
        return total

    # --------------------------------------------------------------- querying
    def match_turn(self, turn: Turn, ticker: str | None = None, k: int = 1) -> list[CrossQuarterMatch]:
        if len(self.store) == 0:
            return []
        qvec = self.embedder.encode([turn.text])[0]

        def _filter(md: dict) -> bool:
            if ticker and md.get("ticker") != ticker:
                return False
            # prefer same speaker role
            return True

        raw = self.store.search(qvec, k=max(k * 4, 8), filter_fn=_filter)
        # prefer same speaker role where possible by boosting score
        role = turn.speaker_role
        boosted: list[tuple[float, VectorRecord]] = []
        for sim, rec in raw:
            boost = 0.05 if rec.metadata.get("speaker_role") == role else 0.0
            boosted.append((sim + boost, rec))
        boosted.sort(key=lambda x: -x[0])

        matches: list[CrossQuarterMatch] = []
        for sim, rec in boosted[:k]:
            matches.append(
                CrossQuarterMatch(
                    current_turn=turn,
                    prior_turn_text=rec.text,
                    prior_quarter=str(rec.metadata.get("quarter", "")),
                    similarity=float(min(1.0, sim)),
                    distance=float(max(0.0, 1.0 - sim)),
                    prior_speaker_role=str(rec.metadata.get("speaker_role", "")),
                )
            )
        return matches

    def compute_semantic_drift(self, current_turns: list[Turn], ticker: str | None = None) -> float:
        """Return average 1 - cosine_similarity between current mgmt turns and their
        nearest prior-quarter analogues.

        Higher values = mgmt is saying *new* things vs. the prior quarter.
        """
        if not current_turns or len(self.store) == 0:
            return 0.0
        mgmt = [t for t in current_turns if t.is_mgmt]
        if not mgmt:
            return 0.0
        distances: list[float] = []
        for t in mgmt:
            matches = self.match_turn(t, ticker=ticker, k=1)
            if matches:
                distances.append(matches[0].distance)
        return float(np.mean(distances)) if distances else 0.0
