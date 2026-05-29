"""Evasion detector.

Scores how evasive a management response is to an analyst question. Uses:
  1) Lexical evasion markers from the hedging lexicon ("I'd rather not...",
     "we don't break that out", "great question", etc.)
  2) Direct-answer test — does the response contain any of the numbers,
     dates, or named entities from the question? Low overlap = likely evasive.
  3) Response-length heuristic — extremely short OR extremely long responses
     to specific questions raise a flag.

Returns a 0–1 score with the specific reasons cited.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.utils.text_utils import Turn
from .hedging_detector import HedgingDetector


NUMBER_RE = re.compile(r"\b\d[\d.,%]*\b")
# crude "named entity" surrogate: capitalized multi-word tokens (Blackwell, CoWoS-L, Q4)
ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]{2,}(?:\s+[A-Z][A-Za-z0-9\-]{2,})?)\b")
# specificity cues in the question
SPECIFIC_Q_MARKERS = [
    "how much", "when", "what percentage", "what % ", "quantify",
    "specifically", "exact", "ballpark", "basis points", "bps",
    "can you break out", "can you split out", "percent of",
]


@dataclass
class EvasionResult:
    score: float                        # 0 = direct, 1 = maximally evasive
    reasons: list[str] = field(default_factory=list)
    entities_in_q: list[str] = field(default_factory=list)
    entities_in_a: list[str] = field(default_factory=list)
    overlap_ratio: float = 0.0

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "reasons": self.reasons,
            "overlap_ratio": round(self.overlap_ratio, 3),
            "entities_in_q": self.entities_in_q,
            "entities_in_a": self.entities_in_a,
        }


class EvasionDetector:
    def __init__(self, hedging: HedgingDetector | None = None) -> None:
        self.hedging = hedging or HedgingDetector()

    def analyze_pair(self, question: Turn, answers: list[Turn]) -> EvasionResult:
        q_text = question.text
        a_text = " ".join(t.text for t in answers) if answers else ""
        return self.analyze_text_pair(q_text, a_text)

    def analyze_text_pair(self, q_text: str, a_text: str) -> EvasionResult:
        reasons: list[str] = []
        score_components: list[float] = []

        # --- 1. lexical evasion markers -----------------------------------
        a_hedging = self.hedging.analyze_text(a_text)
        evasion_markers = (
            a_hedging.category_hits.get("evasion_qa", 0)
            + a_hedging.category_hits.get("non_commitment", 0)
            + a_hedging.category_hits.get("deflection", 0)
        )
        lex_score = min(1.0, evasion_markers / 3.0)
        score_components.append(lex_score)
        if evasion_markers > 0:
            phrases = [p for c, p in a_hedging.matched_phrases if c in {"evasion_qa", "non_commitment", "deflection"}]
            reasons.append(f"evasion markers: {phrases[:4]}")

        # --- 2. entity / number overlap -----------------------------------
        q_entities = self._extract_terms(q_text)
        a_entities = self._extract_terms(a_text)
        if q_entities:
            overlap = len(q_entities & a_entities) / max(1, len(q_entities))
        else:
            overlap = 1.0
        # invert — low overlap on a specific question = more evasive
        is_specific_q = any(m in q_text.lower() for m in SPECIFIC_Q_MARKERS) or bool(NUMBER_RE.search(q_text))
        if is_specific_q:
            overlap_score = max(0.0, 1.0 - overlap)
            score_components.append(overlap_score * 0.8)  # weighted slightly less than lexical
            if overlap < 0.3:
                reasons.append(f"specific question, low term overlap ({overlap:.0%})")
        else:
            overlap_score = 0.0

        # --- 3. length anomaly --------------------------------------------
        q_words = len(q_text.split())
        a_words = len(a_text.split())
        if q_words >= 10 and a_words < 15:
            score_components.append(0.4)
            reasons.append("very short response to a substantive question")
        elif q_words <= 25 and a_words > 180:
            score_components.append(0.2)
            reasons.append("very long response — possible over-explanation / filibuster")

        # --- 4. hedging density (subtle hedging even without explicit evasion)
        if a_hedging.density >= 4.0:
            score_components.append(min(1.0, (a_hedging.density - 4.0) / 6.0 + 0.3))
            reasons.append(f"high hedging density in answer ({a_hedging.density:.1f} per 100 words)")

        # Aggregate — take max of the top two components (so one strong signal is enough,
        # but we don't let many weak signals false-positive).
        score = 0.0
        if score_components:
            top = sorted(score_components, reverse=True)
            score = min(1.0, (top[0] + (top[1] if len(top) > 1 else 0) * 0.4) / 1.4)

        return EvasionResult(
            score=score,
            reasons=reasons,
            entities_in_q=sorted(q_entities),
            entities_in_a=sorted(a_entities),
            overlap_ratio=overlap,
        )

    @staticmethod
    def _extract_terms(text: str) -> set[str]:
        terms: set[str] = set()
        for m in NUMBER_RE.findall(text):
            terms.add(m.lower())
        for m in ENTITY_RE.findall(text):
            token = m.strip()
            # skip generic leading words
            if token.split()[0].lower() in {"the", "i", "we", "you", "they", "our", "their", "and", "but", "however"}:
                continue
            terms.add(token.lower())
        return terms
