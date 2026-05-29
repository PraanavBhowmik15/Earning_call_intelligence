"""Stream a stored transcript as if it were live, emitting intra-call signal
updates every K turns. Demonstrates how the platform would alert a trader
*during* the call.

Run:
    python scripts/simulate_live_call.py                  # defaults to latest NVDA
    python scripts/simulate_live_call.py --quarter Q3_2024
    python scripts/simulate_live_call.py --delay 0.2      # pacing (seconds per turn)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import TRANSCRIPTS_DIR, settings  # noqa: E402
from src.ingestion.simulator import LiveCallSimulator  # noqa: E402
from src.utils.text_utils import Transcript, load_transcript_file  # noqa: E402
from src.rag.cross_quarter import CrossQuarterIndex  # noqa: E402
from src.rag.embeddings import Embedder  # noqa: E402
from src.signal.generator import SignalGenerator  # noqa: E402
from src.analysis.hedging_detector import HedgingDetector  # noqa: E402
from src.analysis.evasion_detector import EvasionDetector  # noqa: E402
from src.analysis.tone_analyzer import ToneAnalyzer  # noqa: E402
from src.analysis.llm_analyzer import LLMAnalyzer  # noqa: E402


def _discover(ticker: str, quarter: str | None) -> tuple[Path, list[Path]]:
    all_files = sorted(TRANSCRIPTS_DIR.glob(f"{ticker}_*.txt"))
    if not all_files:
        raise SystemExit(f"No transcripts for ticker {ticker} found in {TRANSCRIPTS_DIR}")
    if quarter:
        target = [p for p in all_files if quarter in p.stem]
        if not target:
            raise SystemExit(f"Quarter {quarter} not found. Available: {[p.stem for p in all_files]}")
        target_path = target[0]
    else:
        target_path = all_files[-1]
    priors = [p for p in all_files if p != target_path and p.stem < target_path.stem]
    return target_path, priors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--quarter", default=None, help="e.g. Q4_2024")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between turns")
    ap.add_argument("--update-every", type=int, default=6, help="emit signal update every N turns")
    ap.add_argument("--run-llm", action="store_true", help="Run Claude synthesis on each partial update")
    args = ap.parse_args()

    target_path, prior_paths = _discover(args.ticker, args.quarter)
    target_transcript = load_transcript_file(target_path)
    print(f"LIVE SIMULATION: {target_transcript.ticker} {target_transcript.quarter}")
    print(f"  {len(prior_paths)} prior quarters will be indexed for cross-quarter RAG")
    print(f"  anthropic_key={'yes' if settings.has_anthropic else 'no'} | llm synthesis={'on' if args.run_llm else 'off'}")

    # Set up pipeline.
    embedder = Embedder()
    rag = CrossQuarterIndex(embedder=embedder)
    for p in prior_paths:
        rag.add_transcript(load_transcript_file(p))
    hedging = HedgingDetector()
    tone = ToneAnalyzer(hedging)
    evasion = EvasionDetector(hedging)
    llm = LLMAnalyzer(hedging=hedging, tone=tone)
    gen = SignalGenerator(hedging, evasion, tone, llm, rag_index=rag)

    sim = LiveCallSimulator(target_path)

    seen: list = []
    print("\n" + "=" * 80)
    for idx, turn in enumerate(sim.stream(delay_per_turn=args.delay), start=1):
        seen.append(turn)
        label = f"{turn.speaker_role}:{turn.speaker_name}"
        preview = turn.text[:110] + ("…" if len(turn.text) > 110 else "")
        marker = "📢" if turn.is_mgmt else "❓" if turn.is_analyst else "  "
        print(f"[{idx:03d}] {marker} {label:35s} {preview}")

        # Emit intra-call signal updates.
        if idx % args.update_every == 0 and any(t.is_mgmt for t in seen):
            sig = gen.partial(target_transcript, seen, run_llm=args.run_llm)
            print(
                f"      >> SIGNAL so far: composite={sig.composite:+.3f}  "
                f"hedging={sig.features.get('hedging', 0):+.2f}  "
                f"evasion={sig.features.get('evasion', 0):+.2f}  "
                f"tone={sig.features.get('tone', 0):+.2f}  "
                f"drift={sig.features.get('semantic_drift', 0):+.2f}"
            )
            if sig.flagged_qa:
                last = sig.flagged_qa[-1]
                print(f"         ↳ evasive: \"{last['question'][:70]}...\" score={last['score']}")

    # Final signal
    final = gen.generate(target_transcript, run_llm=args.run_llm or True)
    print("\n" + "=" * 80)
    print(f"FINAL SIGNAL {final.ticker} {final.quarter}: composite={final.composite:+.3f}")
    if final.llm:
        print(f"  LLM ({final.llm['source']}): {final.llm['rationale']}")
    for fq in final.flagged_qa[:3]:
        print(f"  flagged Q&A [{fq.get('analyst')}]: {fq['question'][:80]}...  evasion={fq['score']}")
    for cq in final.cross_quarter_examples[:2]:
        print(f"\n  cross-quarter shift:")
        print(f"    now ({final.quarter}):  \"{cq['current_text'][:120]}...\"")
        print(f"    prior ({cq['prior_quarter']}):  \"{cq['prior_text'][:120]}...\"")
        print(f"    distance: {cq['distance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
