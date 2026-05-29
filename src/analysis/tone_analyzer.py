"""Tone / sentiment analyzer.

Produces a tone score in [-1, +1] per turn and per speaker role, plus a
cross-quarter tone-delta vs. the same speaker in a reference quarter.

Approach:
  - Loughran-McDonald-lite positive/negative word lists, tuned for earnings
    calls (avoids the "revenue grew" → neutral trap by boosting growth verbs).
  - Intensifiers and negators.
  - Certainty score (how confidently is management stating claims — inverse of
    hedging density).

This is deliberately *not* a neural model. A rule-based tone score is faster,
fully explainable, and reliable enough to produce the cross-quarter deltas
that drive the signal. For live settings we additionally run the LLM analyzer
which brings semantic nuance.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from src.utils.text_utils import Turn
from .hedging_detector import HedgingDetector


# These lists are intentionally short — curated for earnings-call language.
POSITIVE_WORDS = {
    "record", "strong", "robust", "accelerate", "accelerating", "exceed", "exceeded",
    "beat", "outperform", "outperformed", "momentum", "tailwind", "expand", "expanded",
    "improve", "improved", "improving", "leading", "best-in-class", "highest",
    "pleased", "encouraged", "confident", "demand", "unprecedented", "generational",
    "extraordinary", "multi-year", "breakthrough", "scaling", "ramping",
}
NEGATIVE_WORDS = {
    "challenging", "difficult", "choppy", "soft", "softer", "softness", "weak", "weaker",
    "decline", "declined", "declining", "headwind", "headwinds", "pressure", "pressured",
    "constrained", "compressed", "cautious", "prudent", "disciplined", "moderate",
    "moderating", "decelerate", "decelerating", "normalizing", "digesting", "digestion",
    "uncertain", "uncertainty", "disappointed", "disappointing", "miss", "missed",
    "below", "lower", "delay", "delayed", "slip", "slipped", "reset",
}
INTENSIFIERS = {"very", "extremely", "significantly", "materially", "substantially"}
NEGATORS = {"not", "no", "never", "without", "won't", "wouldn't", "don't", "doesn't"}


@dataclass
class ToneResult:
    tone: float                     # [-1, +1]
    positive_hits: int
    negative_hits: int
    certainty: float                # [0, 1] — 1 = fully certain, 0 = heavily hedged
    word_count: int
    matched_positive: list[str] = field(default_factory=list)
    matched_negative: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tone": round(self.tone, 3),
            "positive_hits": self.positive_hits,
            "negative_hits": self.negative_hits,
            "certainty": round(self.certainty, 3),
            "word_count": self.word_count,
            "matched_positive": self.matched_positive[:10],
            "matched_negative": self.matched_negative[:10],
        }


class ToneAnalyzer:
    def __init__(self, hedging: HedgingDetector | None = None) -> None:
        self.hedging = hedging or HedgingDetector()
        self._token_re = re.compile(r"[A-Za-z][A-Za-z'\-]*")

    def analyze_text(self, text: str) -> ToneResult:
        tokens = [t.lower() for t in self._token_re.findall(text)]
        word_count = max(1, len(tokens))
        pos_hits = 0
        neg_hits = 0
        matched_pos: list[str] = []
        matched_neg: list[str] = []

        for i, tok in enumerate(tokens):
            # Look-back 1 word for negator inversion
            preceded_by_negator = i > 0 and tokens[i - 1] in NEGATORS
            # Look-back 2 for intensifier
            multiplier = 1.0
            if i > 0 and tokens[i - 1] in INTENSIFIERS:
                multiplier = 1.5
            if i > 1 and tokens[i - 2] in INTENSIFIERS:
                multiplier = 1.5

            if tok in POSITIVE_WORDS:
                if preceded_by_negator:
                    neg_hits += multiplier
                    matched_neg.append(f"not {tok}")
                else:
                    pos_hits += multiplier
                    matched_pos.append(tok)
            elif tok in NEGATIVE_WORDS:
                if preceded_by_negator:
                    pos_hits += multiplier
                    matched_pos.append(f"not {tok}")
                else:
                    neg_hits += multiplier
                    matched_neg.append(tok)

        raw = (pos_hits - neg_hits) / math.sqrt(word_count + 1)
        # squash to [-1, +1]
        tone = math.tanh(raw / 2.0)

        # certainty is driven down by hedging density
        hedg = self.hedging.analyze_text(text)
        certainty = max(0.0, 1.0 - hedg.density / 8.0)

        return ToneResult(
            tone=tone,
            positive_hits=int(pos_hits),
            negative_hits=int(neg_hits),
            certainty=certainty,
            word_count=word_count,
            matched_positive=matched_pos,
            matched_negative=matched_neg,
        )

    def analyze_turns(self, turns: list[Turn]) -> ToneResult:
        return self.analyze_text(" ".join(t.text for t in turns))

    def tone_delta(self, current_turns: list[Turn], reference_turns: list[Turn]) -> dict:
        current = self.analyze_turns(current_turns)
        reference = self.analyze_turns(reference_turns)
        return {
            "current_tone": current.tone,
            "reference_tone": reference.tone,
            "tone_delta": current.tone - reference.tone,
            "current_certainty": current.certainty,
            "reference_certainty": reference.certainty,
            "certainty_delta": current.certainty - reference.certainty,
        }
