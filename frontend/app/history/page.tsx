"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { fetchHistory, HistoryEntry } from "@/lib/api";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { TrendingUp, TrendingDown, Minus, ArrowLeft, Clock } from "lucide-react";

function SignalPill({ v }: { v: number }) {
  if (v > 0.2) return (
    <span className="flex items-center gap-1 text-emerald-600 font-semibold">
      <TrendingUp className="h-4 w-4" /> +{v.toFixed(3)}
    </span>
  );
  if (v < -0.2) return (
    <span className="flex items-center gap-1 text-red-500 font-semibold">
      <TrendingDown className="h-4 w-4" /> {v.toFixed(3)}
    </span>
  );
  return (
    <span className="flex items-center gap-1 text-amber-500 font-semibold">
      <Minus className="h-4 w-4" /> {v.toFixed(3)}
    </span>
  );
}

export default function HistoryPage() {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchHistory().then((data) => { setEntries(data); setLoading(false); });
  }, []);

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white border-b border-gray-200">
        <div className="max-w-4xl mx-auto px-6 py-4 flex items-center gap-4">
          <Link href="/">
            <Button variant="ghost" size="sm" className="gap-1.5"><ArrowLeft className="h-4 w-4" /> Back</Button>
          </Link>
          <div className="flex items-center gap-2">
            <TrendingUp className="h-5 w-5 text-blue-600" />
            <span className="font-semibold text-gray-900">Analysis History</span>
          </div>
        </div>
      </header>

      <div className="max-w-4xl mx-auto px-6 py-8">
        {loading ? (
          <p className="text-gray-400 text-center pt-16">Loading…</p>
        ) : entries.length === 0 ? (
          <div className="text-center pt-16">
            <Clock className="h-10 w-10 text-gray-300 mx-auto mb-3" />
            <p className="text-gray-500 font-medium">No analyses yet</p>
            <p className="text-gray-400 text-sm mt-1">Run your first analysis from the home page.</p>
            <Link href="/"><Button className="mt-4">Start Analysis</Button></Link>
          </div>
        ) : (
          <div className="space-y-3">
            {entries.map((e) => (
              <Link key={e.job_id} href={`/results/${e.job_id}`}>
                <Card className="hover:shadow-md transition-shadow cursor-pointer border border-gray-200">
                  <CardContent className="py-4 px-5 flex items-center gap-4">
                    <div className="flex-1">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-gray-900 font-mono">{e.ticker}</span>
                        <Badge variant="outline" className="font-mono text-xs">{e.quarter}</Badge>
                      </div>
                      <p className="text-xs text-gray-400 mt-0.5">{e.turns_seen} segments transcribed</p>
                    </div>
                    <SignalPill v={e.composite} />
                  </CardContent>
                </Card>
              </Link>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
