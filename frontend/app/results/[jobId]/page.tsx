"use client";

import { useEffect, useRef, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { openStream, SignalResult, StreamEvent } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Button } from "@/components/ui/button";
import { TrendingUp, TrendingDown, Minus, ArrowLeft, AlertTriangle, CheckCircle2, Loader2 } from "lucide-react";
import {
  RadialBarChart, RadialBar, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, Tooltip,
} from "recharts";

// ── types ──────────────────────────────────────────────────────────────────────
interface ChunkEntry {
  text: string;
  start: number;
  section: string;
  role: string;
}

// ── helpers ────────────────────────────────────────────────────────────────────
function signalColor(v: number): string {
  if (v > 0.2) return "text-emerald-600";
  if (v < -0.2) return "text-red-500";
  return "text-amber-500";
}
function signalBg(v: number): string {
  if (v > 0.2) return "bg-emerald-50 border-emerald-200";
  if (v < -0.2) return "bg-red-50 border-red-200";
  return "bg-amber-50 border-amber-200";
}
function signalLabel(v: number): string {
  if (v > 0.4) return "Bullish";
  if (v > 0.2) return "Mildly Bullish";
  if (v < -0.4) return "Bearish";
  if (v < -0.2) return "Mildly Bearish";
  return "Neutral";
}
function SignalIcon({ v }: { v: number }) {
  if (v > 0.2) return <TrendingUp className="h-5 w-5 text-emerald-600" />;
  if (v < -0.2) return <TrendingDown className="h-5 w-5 text-red-500" />;
  return <Minus className="h-5 w-5 text-amber-500" />;
}

const FEATURE_LABELS: Record<string, string> = {
  tone: "Tone", certainty: "Certainty", hedging: "Hedging",
  evasion: "Evasion", semantic_drift: "Semantic Drift",
  llm_confidence: "LLM Confidence", llm_shift: "LLM Shift",
};

// ── component ──────────────────────────────────────────────────────────────────
export default function ResultsPage() {
  const { jobId } = useParams<{ jobId: string }>();
  const [status, setStatus] = useState<"connecting" | "running" | "done" | "error">("connecting");
  const [statusMsg, setStatusMsg] = useState("Connecting…");
  const [chunks, setChunks] = useState<ChunkEntry[]>([]);
  const [signal, setSignal] = useState<SignalResult | null>(null);
  const [ticker, setTicker] = useState("");
  const [quarter, setQuarter] = useState("");
  const feedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const es = openStream(jobId);

    es.onmessage = (e) => {
      const event: StreamEvent = JSON.parse(e.data);

      if (event.type === "status") {
        setStatus("running");
        setStatusMsg(event.message ?? "");
      } else if (event.type === "chunk" && event.text) {
        setStatus("running");
        setChunks((prev) => [...prev, {
          text: event.text!,
          start: event.start ?? 0,
          section: event.section ?? "prepared",
          role: event.role ?? "CEO",
        }]);
        setTimeout(() => feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: "smooth" }), 50);
      } else if (event.type === "snapshot" && event.signal) {
        setSignal(event.signal);
        setTicker(event.signal.ticker);
        setQuarter(event.signal.quarter);
      } else if (event.type === "done" && event.signal) {
        setSignal(event.signal);
        setTicker(event.signal.ticker);
        setQuarter(event.signal.quarter);
        setStatus("done");
        setStatusMsg("Analysis complete.");
        es.close();
      } else if (event.type === "error") {
        setStatus("error");
        setStatusMsg(event.message ?? "Unknown error");
        es.close();
      }
    };

    es.onerror = () => {
      if (status !== "done") {
        setStatus("error");
        setStatusMsg("Lost connection to server.");
        es.close();
      }
    };

    return () => es.close();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId]);

  const featureData = signal
    ? Object.entries(signal.features).map(([k, v]) => ({
        name: FEATURE_LABELS[k] ?? k,
        value: parseFloat((Math.abs(v) * 100).toFixed(1)),
        raw: v,
      }))
    : [];

  const gaugeValue = signal ? (signal.composite + 1) / 2 : 0.5;
  const gaugeData = [{ value: gaugeValue * 100 }];

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-6 py-3 flex items-center gap-4">
          <Link href="/">
            <Button variant="ghost" size="sm" className="gap-1.5"><ArrowLeft className="h-4 w-4" /> New analysis</Button>
          </Link>
          <div className="flex items-center gap-2 ml-2">
            <TrendingUp className="h-5 w-5 text-blue-600" />
            <span className="font-semibold text-gray-900">Earnings Intelligence</span>
          </div>
          {ticker && <Badge variant="outline" className="ml-auto font-mono">{ticker} · {quarter}</Badge>}
        </div>
      </header>

      <div className="max-w-6xl mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: live transcript feed */}
        <div className="flex flex-col gap-4">
          {/* Status bar */}
          <Card className={`border ${status === "error" ? "border-red-200 bg-red-50" : status === "done" ? "border-emerald-200 bg-emerald-50" : "border-blue-200 bg-blue-50"}`}>
            <CardContent className="py-3 px-4 flex items-center gap-2">
              {status === "done"
                ? <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                : status === "error"
                ? <AlertTriangle className="h-4 w-4 text-red-500 shrink-0" />
                : <Loader2 className="h-4 w-4 text-blue-600 animate-spin shrink-0" />}
              <p className="text-sm font-medium text-gray-700">{statusMsg}</p>
              {signal && <span className="ml-auto text-xs text-gray-400">{signal.turns_seen} segments</span>}
            </CardContent>
          </Card>

          {/* Live feed */}
          <Card className="flex-1">
            <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-medium text-gray-600">Live Transcript Feed</CardTitle>
            </CardHeader>
            <div ref={feedRef} className="overflow-y-auto h-[420px] p-4 space-y-3 font-mono text-xs">
              {chunks.length === 0 && (
                <p className="text-gray-400 text-center pt-8">Waiting for Whisper chunks…</p>
              )}
              {chunks.map((c, i) => (
                <div key={i} className="flex gap-2">
                  <span className="text-gray-400 shrink-0 w-12 text-right">{Math.floor(c.start / 60)}:{String(Math.floor(c.start % 60)).padStart(2, "0")}</span>
                  <Badge variant={c.section === "qa" ? "secondary" : "outline"} className="h-4 text-[10px] shrink-0 self-start mt-0.5">
                    {c.role}
                  </Badge>
                  <p className="text-gray-700 leading-relaxed">{c.text}</p>
                </div>
              ))}
            </div>
          </Card>
        </div>

        {/* Right: signal panel */}
        <div className="flex flex-col gap-4">
          {/* Composite signal gauge */}
          <Card className={`border ${signal ? signalBg(signal.composite) : ""}`}>
            <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-medium text-gray-600">Composite Signal</CardTitle>
            </CardHeader>
            <CardContent className="py-6 flex flex-col items-center">
              {signal ? (
                <>
                  <div className="h-40 w-40">
                    <ResponsiveContainer width="100%" height="100%">
                      <RadialBarChart innerRadius="60%" outerRadius="100%" startAngle={180} endAngle={0} data={gaugeData}>
                        <RadialBar dataKey="value" cornerRadius={6} fill={signal.composite > 0.2 ? "#10b981" : signal.composite < -0.2 ? "#ef4444" : "#f59e0b"} background={{ fill: "#f3f4f6" }} />
                      </RadialBarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="flex items-center gap-2 mt-2">
                    <SignalIcon v={signal.composite} />
                    <span className={`text-3xl font-bold ${signalColor(signal.composite)}`}>
                      {signal.composite >= 0 ? "+" : ""}{signal.composite.toFixed(3)}
                    </span>
                  </div>
                  <p className={`text-sm font-medium mt-1 ${signalColor(signal.composite)}`}>{signalLabel(signal.composite)}</p>
                  {signal.partial && <Badge variant="secondary" className="mt-2 text-xs">Live snapshot</Badge>}
                </>
              ) : (
                <div className="flex flex-col items-center gap-3 py-4">
                  <div className="h-40 w-40 rounded-full bg-gray-100 flex items-center justify-center">
                    <Loader2 className="h-8 w-8 text-gray-300 animate-spin" />
                  </div>
                  <p className="text-sm text-gray-400">Waiting for first snapshot…</p>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Feature breakdown */}
          {signal && (
            <Card>
              <CardHeader className="py-3 px-4 border-b">
                <CardTitle className="text-sm font-medium text-gray-600">Feature Breakdown</CardTitle>
              </CardHeader>
              <CardContent className="pt-4 pb-2">
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={featureData} layout="vertical" margin={{ left: 8, right: 24 }}>
                      <XAxis type="number" domain={[0, 100]} hide />
                      <YAxis type="category" dataKey="name" width={100} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v) => typeof v === "number" ? `${v.toFixed(1)}%` : v} />
                      <Bar
                        dataKey="value"
                        shape={(props: unknown) => {
                          const p = props as { x: number; y: number; width: number; height: number; raw: number };
                          return <rect x={p.x} y={p.y} width={p.width} height={Math.max(0, p.height)}
                            fill={p.raw < 0 ? "#ef4444" : "#3b82f6"} fillOpacity={0.75} rx={4} />;
                        }}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-xs text-gray-400 text-center mt-1">Blue = positive signal · Red = negative signal</p>
              </CardContent>
            </Card>
          )}

          {/* Flagged Q&A */}
          {signal && (signal.flagged_qa?.length ?? 0) > 0 && (
            <Card>
              <CardHeader className="py-3 px-4 border-b">
                <CardTitle className="text-sm font-medium text-gray-600 flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-amber-500" />
                  Flagged Q&A ({signal.flagged_qa?.length ?? 0})
                </CardTitle>
              </CardHeader>
              <CardContent className="py-3 space-y-3 max-h-64 overflow-y-auto">
                {(signal.flagged_qa ?? []).map((qa, i) => (
                  <div key={i} className="p-3 rounded-lg bg-amber-50 border border-amber-100 text-sm space-y-1">
                    <p className="font-medium text-gray-800">{qa.analyst}: <span className="font-normal italic text-gray-600">{qa.question}</span></p>
                    <p className="text-gray-600 text-xs line-clamp-2">{qa.answer}</p>
                    <div className="flex items-center gap-2 mt-1">
                      <Progress value={qa.score * 100} className="h-1.5 flex-1" />
                      <span className="text-xs text-amber-600 font-medium">{(qa.score * 100).toFixed(0)}% evasion</span>
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}

          {/* LLM summary */}
          {signal?.llm && (
            <Card>
              <CardHeader className="py-3 px-4 border-b">
                <CardTitle className="text-sm font-medium text-gray-600">LLM Synthesis</CardTitle>
              </CardHeader>
              <CardContent className="py-4">
                <p className="text-sm text-gray-700 leading-relaxed">{signal.llm.summary ?? signal.llm.rationale}</p>
                {(signal.llm.key_phrases?.length ?? 0) > 0 && (
                  <div className="flex flex-wrap gap-1.5 mt-3">
                    {(signal.llm.key_phrases ?? []).map((p, i) => (
                      <Badge key={i} variant="secondary" className="text-xs">{p}</Badge>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
