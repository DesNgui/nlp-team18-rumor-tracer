import { useEffect, useState } from "react";
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar,
} from "recharts";
import { api, type Meta, type Stats } from "../api";

const A = "#1f6f8b", B = "#b5442e";

type Key = "root_similarity" | "number_retention" | "words" | "new_numbers_rate";

const CHARTS: { key: Key; title: string; note: string; pct: boolean }[] = [
  { key: "root_similarity", title: "Wording kept from the original", note: "Word-sequence overlap with the original passage, averaged per hop.", pct: true },
  { key: "number_retention", title: "Numbers kept from the original", note: "Share of the original's numbers still present.", pct: true },
  { key: "new_numbers_rate", title: "Hops that introduce a new number", note: "A number not in the original: often an added or changed fact.", pct: true },
  { key: "words", title: "Message length", note: "Average words per message.", pct: false },
];

export default function StatsView({ meta }: { meta: Meta | null }) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.stats().then(setStats).catch((e) => setError(String(e.message ?? e))); }, []);

  if (error) return <p className="error">{error}</p>;
  if (!stats) return <p className="empty">Loading…</p>;

  const hops = [1, 2, 3, 4, 5].map((hop) => {
    const a = stats.by_hop.find((r) => r.chain_label === "A" && r.hop === hop);
    const b = stats.by_hop.find((r) => r.chain_label === "B" && r.hop === hop);
    const row: Record<string, number | null | string> = { hop: `Hop ${hop}` };
    CHARTS.forEach(({ key }) => { row[`A_${key}`] = a?.[key] ?? null; row[`B_${key}`] = b?.[key] ?? null; });
    return row;
  });
  const models = stats.by_model.map((m) => ({
    model: m.model, root_similarity: m.root_similarity, parent_similarity: m.parent_similarity, n: m.n,
  }));
  const labelled = stats.by_hop.reduce((t, r) => t + r.n_labelled, 0);
  const total = stats.by_hop.reduce((t, r) => t + r.n, 0);
  const fmt = (p: boolean) => (v: number) => (p ? `${Math.round(v * 100)}%` : `${Math.round(v)}`);
  const warnings = meta?.report.warnings ?? [];

  return (
    <div className="stats">
      <h1>How the message drifts, hop by hop</h1>
      <p className="lede">
        {total} messages across {meta?.report.complete_chains ?? "–"} complete chains. These measures compare text,
        not meaning, so they show where to look rather than what changed. {labelled} of {total} hops have
        team flags so far; flag rates will be added here once the flags are filled in.
      </p>
      <div className="charts">
        {CHARTS.map((c) => (
          <div className="chart" key={c.key}>
            <h2>{c.title}</h2>
            <p>{c.note}</p>
            <ResponsiveContainer width="100%" height={210}>
              <LineChart data={hops} margin={{ top: 6, right: 10, bottom: 0, left: -12 }}>
                <CartesianGrid stroke="#e8edf1" vertical={false} />
                <XAxis dataKey="hop" tick={{ fontSize: 12 }} />
                <YAxis tickFormatter={fmt(c.pct)} tick={{ fontSize: 12 }} domain={c.pct ? [0, 1] : ["auto", "auto"]} />
                <Tooltip formatter={(v: number) => fmt(c.pct)(v)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line name="Chain A (human first)" dataKey={`A_${c.key}`} stroke={A} strokeWidth={2} dot={{ r: 3 }} />
                <Line name="Chain B (AI only)" dataKey={`B_${c.key}`} stroke={B} strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ))}
        <div className="chart">
          <h2>Wording kept, by retelling model</h2>
          <p>Against the original and against the message each model was given.</p>
          <ResponsiveContainer width="100%" height={210}>
            <BarChart data={models} margin={{ top: 6, right: 10, bottom: 0, left: -12 }}>
              <CartesianGrid stroke="#e8edf1" vertical={false} />
              <XAxis dataKey="model" tick={{ fontSize: 12 }} />
              <YAxis tickFormatter={fmt(true)} tick={{ fontSize: 12 }} domain={[0, 1]} />
              <Tooltip formatter={(v: number) => fmt(true)(v)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar name="vs original" dataKey="root_similarity" fill={A} />
              <Bar name="vs message given" dataKey="parent_similarity" fill="#7d8a97" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      {warnings.length > 0 && (
        <div className="warnings">
          <h2>Data checks from the last import</h2>
          <ul>{warnings.map((w, i) => <li key={i}><b>{w.where}</b>: {w.message}</li>)}</ul>
        </div>
      )}
    </div>
  );
}
