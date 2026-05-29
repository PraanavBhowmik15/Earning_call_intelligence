# Earnings Call Intelligence

> Hear what management is *really* saying.

Retail investors read earnings summaries 24 hours after the call. Institutions have analysts on the call in real time. **This project closes that gap.**

It ingests live earnings call transcripts, detects management tone shifts vs. prior quarters, flags hedging language, evasive answers to analyst questions, and CFO stumbles — and generates a tradable signal during the call, before the market fully prices it in.

---

## What it does

1. **Real-time transcript ingestion** — Whisper API for live audio, Seeking Alpha scraper for post-call transcripts, and a streaming simulator for offline demos.
2. **Cross-quarter semantic comparison** — a lightweight RAG layer embeds every prior-quarter paragraph and retrieves the closest match, so tone shifts become *explainable*: "last quarter mgmt said X, this quarter they're saying Y."
3. **Tone / sentiment shift detection with explainability** — rule-based hedging detection (≈180-phrase lexicon), evasive-Q&A classification, and a Claude-backed synthesizer that scores confidence with citations.
4. **LLM + quant signal fusion** — NLP features are fused into a composite sentiment score, mapped through a linear price-impact model, and backtested against real post-call price moves via `yfinance`.

## Architecture

```
              ┌─────────────────────┐
audio feed ──▶│  Whisper API        │──┐
              └─────────────────────┘  │
              ┌─────────────────────┐  │   ┌──────────────────────┐
SA scrape  ──▶│  Seeking Alpha      │──┼──▶│  Streaming ingest     │
              └─────────────────────┘  │   └──────────┬───────────┘
              ┌─────────────────────┐  │              │
sim file   ──▶│  Simulator (demo)   │──┘              │
              └─────────────────────┘                 ▼
                        ┌──────────────────────────────────────────┐
                        │           Analysis layer                 │
                        │                                          │
                        │   hedging   evasion   tone   LLM synth   │
                        │   detector  detector  score  (Claude)    │
                        └──────────────────────┬───────────────────┘
                                               │
                        ┌──────────────────────▼───────────────────┐
                        │   Cross-quarter RAG                      │
                        │   embeddings + FAISS-style store         │
                        │   retrieves prior-quarter analogues      │
                        └──────────────────────┬───────────────────┘
                                               │
                        ┌──────────────────────▼───────────────────┐
                        │   Signal generator + price-impact model  │
                        │   composite score → basis-point forecast │
                        │   backtest vs yfinance post-call moves   │
                        └──────────────────────────────────────────┘
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env           # add your ANTHROPIC_API_KEY and OPENAI_API_KEY if you have them
```

The project runs **without any API keys** using the rule-based fallback and the included synthetic transcripts. Add keys to unlock live Whisper transcription and Claude-powered synthesis.

## Quick start

```bash
# Full end-to-end demo on the included synthetic NVDA transcripts
python scripts/run_demo.py

# Simulate a live call (streams a transcript chunk-by-chunk, emits signals)
python scripts/simulate_live_call.py --ticker NVDA --quarter Q4_2025

# Pull a real post-call price move backtest via yfinance
python scripts/run_demo.py --backtest-live
```

## Project layout

```
earnings-call-intelligence/
├── README.md
├── requirements.txt
├── .env.example
├── config/
│   └── settings.py
├── src/
│   ├── ingestion/          # whisper, seeking_alpha, simulator
│   ├── analysis/           # hedging, evasion, tone, llm synthesizer
│   ├── rag/                # embeddings, vector store, cross-quarter
│   ├── signal/             # signal generator, price-impact model
│   ├── backtest/           # yfinance backtest
│   └── utils/
├── data/
│   ├── transcripts/        # synthetic sample transcripts (NVDA Q1-Q4 2024, Q1 2025)
│   └── hedging_phrases.json
└── scripts/
    ├── run_demo.py
    └── simulate_live_call.py
```

## How the signal works

For every paragraph spoken on the call we compute:

| Feature | Range | Source |
|---|---|---|
| `hedging_density` | 0 – 1 | phrases per 100 words from a 180-phrase lexicon |
| `evasion_score` | 0 – 1 | rule-based + LLM classifier on Q&A pairs |
| `tone_delta` | -1 – +1 | cosine similarity of sentiment vector vs. same speaker, prior quarter |
| `semantic_drift` | 0 – 1 | average embedding distance from closest prior-quarter paragraphs |
| `llm_confidence` | -1 – +1 | Claude-scored composite with 1-sentence rationale |

These fuse into a `composite_signal ∈ [-1, +1]` which the price-impact model maps to an expected post-call move in basis points. See `src/signal/price_model.py`.

## Running without internet

All NLP components (hedging detector, evasion detector, tone analyzer, RAG with the hashing-embedder fallback, and the rule-based LLM fallback) run fully offline. Only two parts require network:

- `--backtest-live` (pulls prices via `yfinance`)
- `ANTHROPIC_API_KEY` set (routes the final synthesis through Claude instead of the rule-based fallback)
- `OPENAI_API_KEY` set and using the Whisper transcriber on real audio

The demo prints the embedding backend (`sentence-transformers` or `hashing`) on startup so you know which path is active.

## Notes on the sample transcripts

The transcripts in `data/transcripts/` are **synthetic** — they mimic the linguistic patterns of real earnings calls (prepared remarks + Q&A structure, CFO/CEO speaker turns, analyst questions) but the numbers and executive quotes are fabricated for demo purposes. This avoids copyright concerns and lets us inject specific patterns (a CFO hedge in Q3, a tone shift in Q4) so the detectors have something to find.

## License

MIT.
