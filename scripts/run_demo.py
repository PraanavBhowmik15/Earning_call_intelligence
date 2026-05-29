"""End-to-end demo:
  1. Load every synthetic transcript in data/transcripts/.
  2. Build a cross-quarter RAG index over the first N-1 calls.
  3. Score the most recent call (Q4 2024) and the prior ones.
  4. Map signals -> price impact; optionally backtest against real prices.
  5. Emit output/signals.json and output/summary.txt.

Run:
    python scripts/run_demo.py
    python scripts/run_demo.py --backtest-live   # pulls yfinance prices
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import TRANSCRIPTS_DIR, OUTPUT_DIR, settings  # noqa: E402
from src.utils.text_utils import load_transcript_file  # noqa: E402
from src.analysis.hedging_detector import HedgingDetector  # noqa: E402
from src.analysis.evasion_detector import EvasionDetector  # noqa: E402
from src.analysis.tone_analyzer import ToneAnalyzer  # noqa: E402
from src.analysis.llm_analyzer import LLMAnalyzer  # noqa: E402
from src.rag.cross_quarter import CrossQuarterIndex  # noqa: E402
from src.rag.embeddings import Embedder  # noqa: E402
from src.signal.generator import SignalGenerator  # noqa: E402
from src.backtest.backtest import Backtester  # noqa: E402


def discover_transcripts() -> list[Path]:
    return sorted(TRANSCRIPTS_DIR.glob("*.txt"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Earnings Call Intelligence — end-to-end demo")
    ap.add_argument("--ticker", default="NVDA", help="Ticker (default NVDA)")
    ap.add_argument("--backtest-live", action="store_true", help="Pull real prices via yfinance")
    ap.add_argument("--no-llm", action="store_true", help="Skip LLM synthesis (use rule fallback only)")
    args = ap.parse_args()

    transcript_files = discover_transcripts()
    if not transcript_files:
        print(f"No transcripts found in {TRANSCRIPTS_DIR}")
        return 1

    print(f"Found {len(transcript_files)} transcripts:")
    for f in transcript_files:
        print(f"  - {f.name}")

    # Load all transcripts in order (chronological by filename).
    transcripts = [load_transcript_file(p) for p in transcript_files]
    target = transcripts[-1]            # latest quarter
    priors = transcripts[:-1]           # earlier quarters

    print(f"\nTarget: {target.ticker} {target.quarter}  (prior quarters indexed: {len(priors)})")

    # Build RAG index over priors only.
    print(f"\nInitializing embedder... (anthropic_key={'yes' if settings.has_anthropic else 'no'},"
          f" openai_key={'yes' if settings.has_openai else 'no'})")
    embedder = Embedder()
    print(f"Embedding backend: {embedder.backend}  dim={embedder.dim}")
    rag = CrossQuarterIndex(embedder=embedder)
    for prior in priors:
        n = rag.add_transcript(prior)
        print(f"  indexed {n} mgmt paragraphs from {prior.quarter}")

    # Build the shared analyzers.
    hedging = HedgingDetector()
    tone = ToneAnalyzer(hedging)
    evasion = EvasionDetector(hedging)
    llm = LLMAnalyzer(hedging=hedging, tone=tone)
    gen = SignalGenerator(hedging=hedging, evasion=evasion, tone=tone, llm=llm, rag_index=rag)

    run_llm = not args.no_llm

    # Score every quarter — so the backtest has multiple data points.
    all_signals = []
    for t in transcripts:
        # For intermediate quarters, rebuild a smaller RAG index of their priors.
        if t is target:
            sig = gen.generate(t, run_llm=run_llm)
        else:
            # quick local index of quarters that came strictly before this one
            local_rag = CrossQuarterIndex(embedder=embedder)
            for p in transcripts:
                if p is t:
                    break
                local_rag.add_transcript(p)
            local_gen = SignalGenerator(
                hedging=hedging, evasion=evasion, tone=tone, llm=llm,
                rag_index=local_rag if len(local_rag.store) > 0 else None,
            )
            sig = local_gen.generate(t, run_llm=run_llm)
        all_signals.append((t, sig))
        print(f"\n{t.quarter}: composite={sig.composite:+.3f}  features={ {k: round(v, 2) for k, v in sig.features.items()} }")
        if sig.llm:
            print(f"  llm({sig.llm['source']}): {sig.llm['rationale']}")
        if sig.flagged_qa:
            print(f"  {len(sig.flagged_qa)} evasive Q&A flagged")

    # Backtest.
    bt = Backtester()
    for t, sig in all_signals:
        call_date = t.call_date or "2024-01-01"
        bt.add(t.ticker, t.quarter, call_date, sig.composite, fetch_prices=args.backtest_live)
    stats = bt.fit_and_score() if args.backtest_live else {"skipped": "run with --backtest-live for real prices"}

    # Persist outputs.
    OUTPUT_DIR.mkdir(exist_ok=True)
    signals_json = [
        {
            "transcript": t.quarter,
            "call_date": t.call_date,
            **sig.to_dict(),
        }
        for t, sig in all_signals
    ]
    (OUTPUT_DIR / "signals.json").write_text(json.dumps(signals_json, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "backtest.json").write_text(
        json.dumps({"rows": bt.table(), "stats": stats}, indent=2),
        encoding="utf-8",
    )

    # Summary.
    lines = ["EARNINGS CALL INTELLIGENCE — DEMO SUMMARY", "=" * 50]
    for t, sig in all_signals:
        lines.append(
            f"{t.ticker} {t.quarter}  composite={sig.composite:+.3f}  "
            f"tone={sig.features.get('tone', 0):+.2f} "
            f"certainty={sig.features.get('certainty', 0):+.2f} "
            f"hedging={sig.features.get('hedging', 0):+.2f} "
            f"evasion={sig.features.get('evasion', 0):+.2f} "
            f"drift={sig.features.get('semantic_drift', 0):+.2f}"
        )
        if sig.llm:
            lines.append(f"  LLM ({sig.llm['source']}): {sig.llm['rationale']}")
        if sig.flagged_qa:
            for fq in sig.flagged_qa[:2]:
                lines.append(f"  evasive: [{fq.get('analyst')}] \"{fq['question'][:80]}...\" (score={fq['score']})")
    lines.append("")
    lines.append(f"Outputs: {OUTPUT_DIR/'signals.json'}, {OUTPUT_DIR/'backtest.json'}")
    if args.backtest_live:
        lines.append("")
        lines.append("Backtest stats:")
        for k, v in stats.items():
            lines.append(f"  {k}: {v}")
    summary = "\n".join(lines)
    (OUTPUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
