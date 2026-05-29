"use client";

import { useState, useRef } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { startUrlAnalysis, startFileAnalysis } from "@/lib/api";
import { Link2, Upload, Mic, History, TrendingUp } from "lucide-react";
import Link from "next/link";

export default function Home() {
  const router = useRouter();
  const [url, setUrl] = useState("");
  const [ticker, setTicker] = useState("");
  const [quarter, setQuarter] = useState("");
  const [runLlm, setRunLlm] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  async function handleUrlSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!url || !ticker || !quarter) { setError("Please fill in all fields."); return; }
    setError(""); setLoading(true);
    try {
      const jobId = await startUrlAnalysis(url, ticker, quarter, runLlm);
      router.push(`/results/${jobId}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to start analysis.");
      setLoading(false);
    }
  }

  async function handleFileSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || !ticker || !quarter) { setError("Please fill in all fields and select a file."); return; }
    setError(""); setLoading(true);
    try {
      const jobId = await startFileAnalysis(file, ticker, quarter, runLlm);
      router.push(`/results/${jobId}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to start analysis.");
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white border-b border-gray-200">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <TrendingUp className="h-6 w-6 text-blue-600" />
            <span className="text-xl font-semibold text-gray-900">Earnings Intelligence</span>
          </div>
          <Link href="/history">
            <Button variant="ghost" size="sm" className="gap-2">
              <History className="h-4 w-4" /> History
            </Button>
          </Link>
        </div>
      </header>

      <div className="max-w-5xl mx-auto px-6 pt-14 pb-8 text-center">
        <Badge variant="secondary" className="mb-4">Powered by Whisper + Claude</Badge>
        <h1 className="text-4xl font-bold text-gray-900 mb-3">Analyze any earnings call</h1>
        <p className="text-gray-500 text-lg max-w-xl mx-auto">
          Paste a YouTube or webcast URL — or upload an audio file — and get real-time
          hedging, evasion, tone, and sentiment signals.
        </p>
      </div>

      <div className="max-w-2xl mx-auto px-6">
        <Card className="shadow-sm">
          <CardHeader className="pb-2">
            <CardTitle className="text-base font-medium">Start Analysis</CardTitle>
            <CardDescription>Supports YouTube, Brightcove, Vimeo, and most IR webcasts.</CardDescription>
          </CardHeader>
          <CardContent>
            <Tabs defaultValue="url">
              <TabsList className="mb-6 w-full">
                <TabsTrigger value="url" className="flex-1 gap-2"><Link2 className="h-4 w-4" /> URL</TabsTrigger>
                <TabsTrigger value="file" className="flex-1 gap-2"><Upload className="h-4 w-4" /> Upload File</TabsTrigger>
              </TabsList>

              <TabsContent value="url">
                <form onSubmit={handleUrlSubmit} className="space-y-4">
                  <div className="space-y-1.5">
                    <Label htmlFor="url">YouTube / Webcast URL</Label>
                    <Input id="url" placeholder="https://www.youtube.com/watch?v=..." value={url}
                      onChange={(e) => setUrl(e.target.value)} disabled={loading} />
                  </div>
                  <TickerQuarterFields ticker={ticker} setTicker={setTicker} quarter={quarter} setQuarter={setQuarter} disabled={loading} />
                  <LlmToggle runLlm={runLlm} setRunLlm={setRunLlm} disabled={loading} />
                  {error && <p className="text-sm text-red-500">{error}</p>}
                  <Button type="submit" className="w-full" disabled={loading}>
                    {loading ? "Starting…" : "Analyze Call"}
                  </Button>
                </form>
              </TabsContent>

              <TabsContent value="file">
                <form onSubmit={handleFileSubmit} className="space-y-4">
                  <div className="space-y-1.5">
                    <Label>Audio File</Label>
                    <div className="border-2 border-dashed border-gray-200 rounded-lg p-8 text-center cursor-pointer hover:border-blue-400 transition-colors"
                      onClick={() => fileRef.current?.click()}>
                      <Mic className="h-8 w-8 text-gray-400 mx-auto mb-2" />
                      {file
                        ? <p className="text-sm font-medium text-gray-700">{file.name}</p>
                        : <p className="text-sm text-gray-500">Click to select MP3, WAV, M4A…</p>}
                    </div>
                    <input ref={fileRef} type="file" accept="audio/*" className="hidden"
                      onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
                  </div>
                  <TickerQuarterFields ticker={ticker} setTicker={setTicker} quarter={quarter} setQuarter={setQuarter} disabled={loading} />
                  <LlmToggle runLlm={runLlm} setRunLlm={setRunLlm} disabled={loading} />
                  {error && <p className="text-sm text-red-500">{error}</p>}
                  <Button type="submit" className="w-full" disabled={loading}>
                    {loading ? "Starting…" : "Analyze File"}
                  </Button>
                </form>
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>

        <div className="mt-6 grid grid-cols-3 gap-4 text-center text-sm text-gray-500 pb-12">
          {[
            ["Live streaming", "Signal updates chunk-by-chunk as Whisper transcribes"],
            ["Cross-quarter RAG", "Compares tone drift against prior quarters"],
            ["Explainable signals", "Flagged Q&A, hedging phrases, LLM synthesis"],
          ].map(([title, desc]) => (
            <div key={title}>
              <p className="font-medium text-gray-700">{title}</p>
              <p>{desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function TickerQuarterFields({ ticker, setTicker, quarter, setQuarter, disabled }: {
  ticker: string; setTicker: (v: string) => void;
  quarter: string; setQuarter: (v: string) => void;
  disabled: boolean;
}) {
  return (
    <div className="grid grid-cols-2 gap-4">
      <div className="space-y-1.5">
        <Label htmlFor="ticker">Ticker</Label>
        <Input id="ticker" placeholder="NVDA" value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())} disabled={disabled} className="uppercase" />
      </div>
      <div className="space-y-1.5">
        <Label htmlFor="quarter">Quarter</Label>
        <Input id="quarter" placeholder="Q1_2025" value={quarter}
          onChange={(e) => setQuarter(e.target.value)} disabled={disabled} />
      </div>
    </div>
  );
}

function LlmToggle({ runLlm, setRunLlm, disabled }: { runLlm: boolean; setRunLlm: (v: boolean) => void; disabled: boolean }) {
  return (
    <label className="flex items-center gap-3 cursor-pointer">
      <div className={`relative w-10 h-5 rounded-full transition-colors ${runLlm ? "bg-blue-600" : "bg-gray-200"} ${disabled ? "opacity-50" : ""}`}
        onClick={() => !disabled && setRunLlm(!runLlm)}>
        <div className={`absolute top-0.5 left-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform ${runLlm ? "translate-x-5" : ""}`} />
      </div>
      <span className="text-sm text-gray-600">
        Run LLM synthesis <span className="text-gray-400">(needs ANTHROPIC_API_KEY)</span>
      </span>
    </label>
  );
}
