# Earnings Call Intelligence

> Hear what management is *really* saying.

Retail investors read earnings summaries 24 hours after the call. Institutions have analysts on the call in real time. **This project closes that gap.**

It ingests live earnings call audio (YouTube, IR webcasts, or uploaded files), transcribes via Whisper, detects management tone shifts vs. prior quarters, flags hedging language and evasive Q&A answers — and generates an explainable signal during the call, before the market fully prices it in.

---

## Quick Start (Web UI)

The fastest way to use the project is through the web dashboard.

### 1. Install prerequisites

```bash
# Python dependencies
pip install -r requirements.txt

# Node.js dependencies (requires Node 18+)
cd frontend && npm install && cd ..
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```
OPENAI_API_KEY=sk-...        # required for Whisper transcription
ANTHROPIC_API_KEY=sk-ant-... # optional — enables Claude LLM synthesis
```

> The app runs without any keys using the rule-based fallback and offline demo mode. Keys unlock live Whisper transcription and Claude-powered synthesis.

Also install **ffmpeg** (required for audio chunking):

```powershell
winget install ffmpeg   # Windows
```

### 3. Launch both servers

```powershell
.\start.ps1
```

This opens two terminal windows and starts:
- **Backend** → `http://localhost:8000` (FastAPI)
- **Frontend** → `http://localhost:3000` (Next.js)

Then open **http://localhost:3000** in your browser.

---

## Web UI

### Analyze page

Paste any YouTube or IR webcast URL, enter the ticker and quarter, and click **Analyze Call**. Or switch to the **Upload File** tab to upload a local MP3/WAV/M4A.

![Analyze page — URL input form with ticker, quarter, and LLM toggle]

### Live Results page

As Whisper transcribes the audio chunk-by-chunk, the dashboard updates in real time:

- **Live Transcript Feed** — every 30-second chunk appears as it is transcribed, labeled with timestamp, section (prepared / Q&A), and inferred speaker role
- **Composite Signal gauge** — a radial dial from -1 (Bearish) to +1 (Bullish), updated after every 5 chunks
- **Feature Breakdown** — horizontal bar chart for tone, certainty, hedging, evasion, semantic drift, and LLM scores
- **Flagged Q&A** — analyst questions that triggered high evasion scores, with an evasion percentage bar
- **LLM Synthesis** — Claude's one-paragraph summary and key phrases (if `ANTHROPIC_API_KEY` is set)

### History page

All past analyses are listed with ticker, quarter, and composite signal. Click any entry to revisit its results.

---

## CLI (alternative to the UI)

```bash
# Analyze a YouTube or webcast URL (download + transcribe + score)
python main.py url "https://youtube.com/watch?v=..." --ticker NVDA --quarter Q1_2025 --run-llm

# Analyze a local audio file
python main.py transcribe path/to/call.mp3 --ticker NVDA --quarter Q1_2025

# Score a text transcript file (no audio needed)
python main.py score data/transcripts/NVDA_Q4_2024.txt

# Stream a stored transcript as a simulated live call
python main.py live --ticker NVDA --quarter Q4_2024

# Run the full end-to-end demo on included synthetic transcripts
python main.py demo
```

---

## Architecture

```
              ┌──────────────────────┐
YouTube/URL ──▶│  yt-dlp downloader   │──┐
              └──────────────────────┘  │
              ┌──────────────────────┐  │   ┌─────────────────────┐
Audio file ───▶│  Whisper API chunks  │──┼──▶│  FastAPI (SSE)       │
              └──────────────────────┘  │   └──────────┬──────────┘
              ┌──────────────────────┐  │              │
Text file ────▶│  Transcript parser   │──┘              ▼
              └──────────────────────┘       Next.js dashboard
                                                       │
                        ┌──────────────────────────────▼──────────┐
                        │           Analysis layer                 │
                        │  hedging  evasion  tone  LLM (Claude)   │
                        └──────────────────────┬───────────────────┘
                                               │
                        ┌──────────────────────▼───────────────────┐
                        │   Cross-quarter RAG                      │
                        │   numpy vector store + cosine search     │
                        │   retrieves prior-quarter analogues      │
                        └──────────────────────┬───────────────────┘
                                               │
                        ┌──────────────────────▼───────────────────┐
                        │   Signal generator + price-impact model  │
                        │   composite score ∈ [-1, +1]            │
                        └──────────────────────────────────────────┘
```

---

## How the signal works

For every paragraph spoken on the call we compute:

| Feature | Range | Source |
|---|---|---|
| `tone` | -1 – +1 | sentiment vector vs. same speaker, prior quarter |
| `certainty` | 0 – 1 | certainty word density |
| `hedging` | 0 – 1 | phrases per 100 words from a 180-phrase lexicon |
| `evasion` | 0 – 1 | rule-based + LLM classifier on Q&A pairs |
| `semantic_drift` | 0 – 1 | avg embedding distance from prior-quarter paragraphs |
| `llm_confidence` | -1 – +1 | Claude-scored composite with 1-sentence rationale |

These fuse into `composite_signal ∈ [-1, +1]` which maps to an expected post-call move in basis points. See [src/signal/generator.py](src/signal/generator.py) and [src/signal/price_model.py](src/signal/price_model.py).

---

## Project layout

```
earnings-call-intelligence/
├── start.ps1               ← launch both servers at once
├── main.py                 ← CLI entry point
├── requirements.txt
├── .env.example
│
├── api/
│   └── server.py           ← FastAPI backend (SSE streaming, job store)
│
├── frontend/               ← Next.js 16 + Tailwind + shadcn/ui
│   ├── app/
│   │   ├── page.tsx        ← Analyze page (URL / file upload)
│   │   ├── results/[jobId] ← Live results dashboard
│   │   └── history/        ← Past analyses
│   └── lib/api.ts          ← API client + TypeScript types
│
├── config/
│   └── settings.py
│
├── src/
│   ├── ingestion/
│   │   ├── audio_downloader.py   ← yt-dlp wrapper
│   │   ├── whisper_transcriber.py
│   │   ├── seeking_alpha.py
│   │   └── simulator.py
│   ├── analysis/           ← hedging, evasion, tone, LLM synthesizer
│   ├── rag/                ← embeddings, numpy vector store, cross-quarter
│   ├── signal/             ← generator, price-impact model
│   ├── backtest/
│   └── utils/
│
├── data/
│   ├── transcripts/        ← sample NVDA Q1–Q4 2024 transcripts
│   ├── audio/              ← downloaded audio files (git-ignored)
│   └── hedging_phrases.json
│
└── scripts/
    ├── run_demo.py
    └── simulate_live_call.py
```

---

## Running without internet

All NLP components run fully offline (hedging detector, evasion, tone, numpy RAG, rule-based LLM fallback). Only these require network:

| Feature | Requires |
|---|---|
| Live audio transcription | `OPENAI_API_KEY` + ffmpeg |
| URL download | yt-dlp + ffmpeg |
| LLM synthesis | `ANTHROPIC_API_KEY` |
| Live price backtest | `yfinance` (public API) |

---

## Sample transcripts

The transcripts in `data/transcripts/` are **synthetic** — they mimic real earnings call structure (prepared remarks + Q&A, CFO/CEO turns, analyst questions) but the numbers and quotes are fabricated. This avoids copyright issues and lets us inject specific patterns (a CFO hedge in Q3, a tone shift in Q4) for the detectors to find.

---

## License

MIT.
