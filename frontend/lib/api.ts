export const API = "http://localhost:8000";

export interface StreamEvent {
  type: "status" | "chunk" | "snapshot" | "done" | "error";
  message?: string;
  text?: string;
  start?: number;
  end?: number;
  section?: string;
  role?: string;
  signal?: SignalResult;
}

export interface SignalResult {
  ticker: string;
  quarter: string;
  composite: number;
  features: {
    tone: number;
    certainty: number;
    hedging: number;
    evasion: number;
    semantic_drift: number;
    llm_confidence: number;
    llm_shift: number;
  };
  flagged_qa: FlaggedQA[];
  top_hedging_phrases: [string, string][];
  cross_quarter_examples: CrossQuarterExample[];
  llm: LLMResult | null;
  partial: boolean;
  turns_seen: number;
}

export interface FlaggedQA {
  question: string;
  analyst: string;
  answer: string;
  answered_by: string;
  score: number;
}

export interface CrossQuarterExample {
  current_text: string;
  prior_text: string;
  prior_quarter: string;
  similarity: number;
  distance: number;
}

export interface LLMResult {
  confidence: number;
  sentiment_shift: number;
  rationale: string;
  source: string;
  hedging_flags: string[];
  evasion_flags: string[];
  // UI-facing aliases added by to_dict()
  summary: string;
  key_phrases: string[];
}

export interface HistoryEntry {
  job_id: string;
  ticker: string;
  quarter: string;
  composite: number;
  turns_seen: number;
}

export async function startUrlAnalysis(
  url: string,
  ticker: string,
  quarter: string,
  runLlm: boolean
): Promise<string> {
  const res = await fetch(`${API}/api/analyze/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, ticker, quarter, run_llm: runLlm }),
  });
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  return data.job_id;
}

export async function startFileAnalysis(
  file: File,
  ticker: string,
  quarter: string,
  runLlm: boolean
): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  form.append("ticker", ticker);
  form.append("quarter", quarter);
  form.append("run_llm", String(runLlm));
  const res = await fetch(`${API}/api/analyze/file`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  return data.job_id;
}

export function openStream(jobId: string): EventSource {
  return new EventSource(`${API}/api/stream/${jobId}`);
}

export async function fetchHistory(): Promise<HistoryEntry[]> {
  const res = await fetch(`${API}/api/history`);
  if (!res.ok) return [];
  return res.json();
}
