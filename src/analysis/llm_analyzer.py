"""Claude-backed LLM analyzer for semantic tone synthesis.

Takes (1) a block of management speech, and optionally (2) a matched
prior-quarter excerpt, and produces a compact JSON verdict with:

    confidence        : float in [-1, +1]   (overall management confidence)
    sentiment_shift   : float in [-1, +1]   (shift vs prior quarter, if provided)
    hedging_flags     : list[str]            (specific phrases that concern us)
    evasion_flags     : list[str]            (specific evasive patterns)
    rationale         : str                  (one-sentence explanation)

Works offline — if no ANTHROPIC_API_KEY is configured we fall back to a
deterministic rule-based synthesizer that re-uses the HedgingDetector and
ToneAnalyzer outputs. This means the pipeline is fully runnable for demos
and CI without keys, while upgrading to Claude when the key is present.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from config import settings
from .hedging_detector import HedgingDetector
from .tone_analyzer import ToneAnalyzer


SYSTEM_PROMPT = """You are an equity research analyst listening to a live earnings call.
Your job is to detect *what management is really saying* beneath the prepared talking points.

You will receive:
  - CURRENT: a block of management speech from today's call.
  - PRIOR (optional): the closest-matching passage from a prior quarter's call.

Return a JSON object EXACTLY matching this schema:
{
  "confidence": <float in [-1, +1], overall confidence of management tone>,
  "sentiment_shift": <float in [-1, +1], change vs PRIOR; 0 if no PRIOR>,
  "hedging_flags": [<string>, ...],
  "evasion_flags": [<string>, ...],
  "rationale": "<one sentence>"
}

Guidelines:
  - Focus on *shifts*: new hedges, softer guidance language, unusual deflection.
  - Be specific. Cite the actual phrases rather than paraphrasing.
  - If nothing is notable, return near-zero scores and empty flag arrays.
  - Output valid JSON only. No markdown, no prose outside the JSON.
"""


@dataclass
class LLMAnalysis:
    confidence: float = 0.0
    sentiment_shift: float = 0.0
    hedging_flags: list[str] = field(default_factory=list)
    evasion_flags: list[str] = field(default_factory=list)
    rationale: str = ""
    source: str = "fallback"          # "claude" | "fallback"

    def to_dict(self) -> dict:
        return {
            "confidence": round(self.confidence, 3),
            "sentiment_shift": round(self.sentiment_shift, 3),
            "hedging_flags": self.hedging_flags[:10],
            "evasion_flags": self.evasion_flags[:10],
            "rationale": self.rationale,
            "source": self.source,
            # UI-facing aliases
            "summary": self.rationale,
            "key_phrases": (self.hedging_flags + self.evasion_flags)[:10],
        }


class LLMAnalyzer:
    def __init__(
        self,
        anthropic_key: str | None = None,
        model: str | None = None,
        hedging: HedgingDetector | None = None,
        tone: ToneAnalyzer | None = None,
    ) -> None:
        self.api_key = anthropic_key or settings.anthropic_api_key
        self.model = model or settings.anthropic_model
        self.hedging = hedging or HedgingDetector()
        self.tone = tone or ToneAnalyzer(self.hedging)
        self._client = None

    # ------------------------------------------------------------------ client
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        try:
            import anthropic
        except ImportError:
            return None
        self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    # ------------------------------------------------------------------ analyze
    def analyze(self, current: str, prior: str | None = None) -> LLMAnalysis:
        client = self._ensure_client()
        if client is None:
            return self._fallback(current, prior)
        try:
            return self._call_claude(client, current, prior)
        except Exception as e:
            fallback = self._fallback(current, prior)
            fallback.rationale = (fallback.rationale + f" [llm error: {type(e).__name__}]").strip()
            return fallback

    # ------------------------------------------------------------------ claude
    def _call_claude(self, client, current: str, prior: str | None) -> LLMAnalysis:
        user_content = f"CURRENT:\n{current.strip()}\n\n"
        if prior:
            user_content += f"PRIOR:\n{prior.strip()}\n"
        else:
            user_content += "PRIOR: (none provided)\n"

        message = client.messages.create(
            model=self.model,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        # Claude returns content blocks; we expect a single text block of JSON.
        raw = ""
        for block in message.content:
            if getattr(block, "type", "") == "text":
                raw += block.text
        raw = raw.strip()
        # Tolerate accidental markdown fencing
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # try to extract a JSON object
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            data = json.loads(m.group(0)) if m else {}

        return LLMAnalysis(
            confidence=float(data.get("confidence", 0.0)),
            sentiment_shift=float(data.get("sentiment_shift", 0.0)),
            hedging_flags=list(data.get("hedging_flags", []))[:20],
            evasion_flags=list(data.get("evasion_flags", []))[:20],
            rationale=str(data.get("rationale", "")),
            source="claude",
        )

    # ------------------------------------------------------------------ fallback
    def _fallback(self, current: str, prior: str | None) -> LLMAnalysis:
        tone_now = self.tone.analyze_text(current)
        hedg_now = self.hedging.analyze_text(current)
        confidence = tone_now.tone * 0.6 + (tone_now.certainty - 0.5) * 0.8
        confidence = max(-1.0, min(1.0, confidence))

        shift = 0.0
        if prior:
            tone_prior = self.tone.analyze_text(prior)
            hedg_prior = self.hedging.analyze_text(prior)
            shift = (tone_now.tone - tone_prior.tone) - (
                (hedg_now.density - hedg_prior.density) / 8.0
            )
            shift = max(-1.0, min(1.0, shift))

        hedging_flags = [
            p for cat, p in hedg_now.matched_phrases
            if cat in {"uncertainty", "weak_modal", "delay", "negative_intensifier"}
        ][:8]
        evasion_flags = [
            p for cat, p in hedg_now.matched_phrases
            if cat in {"evasion_qa", "non_commitment", "deflection", "cfo_stumble_markers"}
        ][:8]

        rationale_bits: list[str] = []
        if hedg_now.density >= 3.5:
            rationale_bits.append(f"hedging density elevated ({hedg_now.density:.1f}/100w)")
        if tone_now.tone < -0.1:
            rationale_bits.append("negative-leaning language")
        elif tone_now.tone > 0.3:
            rationale_bits.append("confident, positive tone")
        if prior:
            if shift < -0.15:
                rationale_bits.append("notable negative shift vs prior quarter")
            elif shift > 0.15:
                rationale_bits.append("notable positive shift vs prior quarter")
        if not rationale_bits:
            rationale_bits.append("no strong signal")

        return LLMAnalysis(
            confidence=confidence,
            sentiment_shift=shift,
            hedging_flags=hedging_flags,
            evasion_flags=evasion_flags,
            rationale="; ".join(rationale_bits),
            source="fallback",
        )
