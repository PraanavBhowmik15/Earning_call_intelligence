"""Signal generator — fuses hedging, evasion, tone, semantic drift, and LLM
confidence into a composite signal in [-1, +1].

Designed to be called incrementally during a live call (for intra-call
signal updates) or once at the end (for a post-call signal).

Every CallSignal object is explainable — it carries the feature vector and
the top flagged phrases/turns that drove the score.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from src.utils.text_utils import Turn, Transcript
from src.analysis.hedging_detector import HedgingDetector
from src.analysis.evasion_detector import EvasionDetector
from src.analysis.tone_analyzer import ToneAnalyzer
from src.analysis.llm_analyzer import LLMAnalyzer, LLMAnalysis
from src.rag.cross_quarter import CrossQuarterIndex, CrossQuarterMatch


# Weights for the composite signal — calibrated to give each feature
# reasonable range on the NVDA sample transcripts. Tune on real data.
DEFAULT_WEIGHTS = {
    "tone": 0.25,
    "certainty": 0.20,
    "hedging": -0.20,       # high hedging density is negative
    "evasion": -0.20,       # evasive Q&A is negative
    "semantic_drift": -0.10,
    "llm_confidence": 0.25,
    "llm_shift": 0.25,
}


@dataclass
class CallSignal:
    ticker: str
    quarter: str
    composite: float                         # in [-1, +1]
    features: dict = field(default_factory=dict)
    flagged_qa: list[dict] = field(default_factory=list)
    top_hedging_phrases: list[tuple[str, str]] = field(default_factory=list)
    cross_quarter_examples: list[dict] = field(default_factory=list)
    llm: dict | None = None
    partial: bool = False                    # True for mid-call snapshots
    turns_seen: int = 0

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "quarter": self.quarter,
            "composite": round(self.composite, 4),
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "flagged_qa": self.flagged_qa,
            "top_hedging_phrases": self.top_hedging_phrases,
            "cross_quarter_examples": self.cross_quarter_examples,
            "llm": self.llm,
            "partial": self.partial,
            "turns_seen": self.turns_seen,
        }


class SignalGenerator:
    def __init__(
        self,
        hedging: HedgingDetector | None = None,
        evasion: EvasionDetector | None = None,
        tone: ToneAnalyzer | None = None,
        llm: LLMAnalyzer | None = None,
        rag_index: CrossQuarterIndex | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.hedging = hedging or HedgingDetector()
        self.evasion = evasion or EvasionDetector(self.hedging)
        self.tone = tone or ToneAnalyzer(self.hedging)
        self.llm = llm or LLMAnalyzer(hedging=self.hedging, tone=self.tone)
        self.rag = rag_index
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}

    # ----------------------------------------------------------- full analysis
    def generate(self, transcript: Transcript, run_llm: bool = True) -> CallSignal:
        return self._generate(transcript, transcript.turns, run_llm=run_llm, partial=False)

    def partial(self, transcript: Transcript, turns_so_far: list[Turn], run_llm: bool = False) -> CallSignal:
        """For intra-call snapshots — cheaper by default (no LLM by default)."""
        return self._generate(transcript, turns_so_far, run_llm=run_llm, partial=True)

    # -------------------------------------------------------------- internal
    def _generate(
        self,
        transcript: Transcript,
        turns: list[Turn],
        run_llm: bool,
        partial: bool,
    ) -> CallSignal:
        mgmt = [t for t in turns if t.is_mgmt]
        if not mgmt:
            return CallSignal(
                ticker=transcript.ticker,
                quarter=transcript.quarter,
                composite=0.0,
                features={},
                partial=partial,
                turns_seen=len(turns),
            )

        # Combined mgmt text (all turns so far).
        mgmt_text = " ".join(t.text for t in mgmt)

        # --- hedging + tone + certainty ---------------------------------
        hedg = self.hedging.analyze_text(mgmt_text)
        tone_res = self.tone.analyze_text(mgmt_text)
        hedging_feat = max(-1.0, min(1.0, (hedg.density - 3.0) / 5.0))  # center ~3/100w
        tone_feat = tone_res.tone
        certainty_feat = tone_res.certainty * 2 - 1  # map [0,1] -> [-1,+1]

        # --- evasion scored on the Q&A pairs seen so far ----------------
        # Build Q&A pairs from the subset of turns we've seen.
        subset_transcript = Transcript(
            ticker=transcript.ticker,
            quarter=transcript.quarter,
            turns=turns,
        )
        pairs = subset_transcript.qa_pairs()
        evasion_scores: list[float] = []
        flagged_qa: list[dict] = []
        for q, answers in pairs:
            res = self.evasion.analyze_pair(q, answers)
            evasion_scores.append(res.score)
            if res.score >= 0.4:
                flagged_qa.append(
                    {
                        "question": q.text,
                        "analyst": q.speaker_name,
                        "answer": " ".join(a.text for a in answers)[:400],
                        "answered_by": answers[0].speaker_role + ": " + answers[0].speaker_name if answers else "",
                        **res.to_dict(),
                    }
                )
        avg_evasion = sum(evasion_scores) / len(evasion_scores) if evasion_scores else 0.0
        evasion_feat = min(1.0, avg_evasion * 1.5)

        # --- semantic drift via RAG -------------------------------------
        drift = 0.0
        cross_examples: list[dict] = []
        if self.rag is not None and len(self.rag.store) > 0:
            # Only use prepared remarks for drift (more comparable across quarters).
            drift_turns = [t for t in mgmt if t.section == "prepared"] or mgmt
            drift = self.rag.compute_semantic_drift(drift_turns, ticker=transcript.ticker)
            # Surface top 3 highest-drift turns as cross-quarter examples.
            scored: list[tuple[float, CrossQuarterMatch]] = []
            for t in drift_turns:
                matches = self.rag.match_turn(t, ticker=transcript.ticker, k=1)
                if matches:
                    scored.append((matches[0].distance, matches[0]))
            scored.sort(key=lambda x: -x[0])
            cross_examples = [m.to_dict() for _, m in scored[:3]]
        drift_feat = min(1.0, drift * 1.5)

        # --- LLM synthesis ----------------------------------------------
        llm_out: Optional[LLMAnalysis] = None
        llm_conf_feat = 0.0
        llm_shift_feat = 0.0
        if run_llm:
            prior_text = ""
            if cross_examples:
                # Use matched prior passages as context
                prior_text = "\n\n".join(ex["prior_text"] for ex in cross_examples)
            llm_out = self.llm.analyze(current=mgmt_text[:6000], prior=prior_text or None)
            llm_conf_feat = llm_out.confidence
            llm_shift_feat = llm_out.sentiment_shift

        # --- composite -------------------------------------------------
        w = self.weights
        features = {
            "tone": tone_feat,
            "certainty": certainty_feat,
            "hedging": hedging_feat,
            "evasion": evasion_feat,
            "semantic_drift": drift_feat,
            "llm_confidence": llm_conf_feat,
            "llm_shift": llm_shift_feat,
        }
        composite = (
            w["tone"] * tone_feat
            + w["certainty"] * certainty_feat
            + w["hedging"] * hedging_feat
            + w["evasion"] * evasion_feat
            + w["semantic_drift"] * drift_feat
            + w["llm_confidence"] * llm_conf_feat
            + w["llm_shift"] * llm_shift_feat
        )
        # normalize by absolute sum of weights that were actually active
        active = sum(abs(v) for k, v in w.items() if features.get(k) is not None)
        composite = max(-1.0, min(1.0, composite / max(0.0001, active)))

        return CallSignal(
            ticker=transcript.ticker,
            quarter=transcript.quarter,
            composite=composite,
            features=features,
            flagged_qa=flagged_qa,
            top_hedging_phrases=hedg.matched_phrases[:10],
            cross_quarter_examples=cross_examples,
            llm=llm_out.to_dict() if llm_out else None,
            partial=partial,
            turns_seen=len(turns),
        )
