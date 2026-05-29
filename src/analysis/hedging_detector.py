"""Rule-based hedging / uncertainty / CFO-stumble detector.

Uses the ~180-phrase lexicon in data/hedging_phrases.json. For every turn we
compute a per-category hit count and an overall hedging density (phrases per
100 words). Output is explainable — we return the exact phrases matched so
downstream code can surface them as citations.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import DATA_DIR
from src.utils.text_utils import Turn


@dataclass
class HedgingResult:
    density: float                       # phrases per 100 words
    total_hits: int
    word_count: int
    category_hits: dict[str, int] = field(default_factory=dict)
    matched_phrases: list[tuple[str, str]] = field(default_factory=list)  # (category, phrase)

    def is_elevated(self, threshold: float = 2.5) -> bool:
        return self.density >= threshold

    def to_dict(self) -> dict:
        return {
            "density": round(self.density, 3),
            "total_hits": self.total_hits,
            "word_count": self.word_count,
            "category_hits": self.category_hits,
            "matched_phrases": self.matched_phrases[:20],
        }


class HedgingDetector:
    """Fast exact-phrase hedging matcher, explainable by design."""

    def __init__(self, lexicon_path: str | Path | None = None) -> None:
        path = Path(lexicon_path or DATA_DIR / "hedging_phrases.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.categories: dict[str, list[str]] = {
            **raw.get("categories", {}),
            **raw.get("speaker_specific", {}),
        }
        # Pre-compile regex per category for fast matching.
        self._patterns: dict[str, re.Pattern] = {}
        for cat, phrases in self.categories.items():
            # Sort longest-first so "we'll circle back" beats "we'll"
            escaped = [re.escape(p) for p in sorted(phrases, key=len, reverse=True)]
            pattern = r"\b(" + "|".join(escaped) + r")\b"
            self._patterns[cat] = re.compile(pattern, re.IGNORECASE)

    def analyze_text(self, text: str) -> HedgingResult:
        word_count = max(1, len(text.split()))
        hits = 0
        cat_hits: dict[str, int] = {}
        matched: list[tuple[str, str]] = []
        for cat, pat in self._patterns.items():
            found = pat.findall(text)
            if found:
                cat_hits[cat] = len(found)
                hits += len(found)
                for m in found:
                    matched.append((cat, m))
        density = hits / word_count * 100.0
        return HedgingResult(
            density=density,
            total_hits=hits,
            word_count=word_count,
            category_hits=cat_hits,
            matched_phrases=matched,
        )

    def analyze_turn(self, turn: Turn) -> HedgingResult:
        return self.analyze_text(turn.text)

    def analyze_turns(self, turns: list[Turn]) -> HedgingResult:
        """Aggregate across many turns (e.g. all CFO prepared remarks)."""
        combined = " ".join(t.text for t in turns)
        return self.analyze_text(combined)
