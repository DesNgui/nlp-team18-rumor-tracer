import { useEffect, useState } from "react";
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar,
} from "recharts";
import { api, type Meta, type Stats } from "../api";

/* Series colours stay off the drift scale (rust to teal), so a chain never reads as "drifted". */
const A = "#1d2329", B = "#1f5f86", GREY = "#a3a7ab", GRID = "rgba(29, 35, 41, .08)";
const AXIS = { fontSize: 13, fill: "#646b72" };

function SeriesKey() {
  return (
    <div className="series-key" aria-hidden>
      <span><svg viewBox="0 0 28 10"><line x1="0" y1="5" x2="28" y2="5" stroke={A} strokeWidth="2" /><circle cx="14" cy="5" r="3" fill={A} /></svg>Chain A, team member first</span>
      <span><svg viewBox="0 0 28 10"><line x1="0" y1="5" x2="28" y2="5" stroke={B} strokeWidth="2" strokeDasharray="5 3" /><rect x="11" y="2" width="6" height="6" fill={B} /></svg>Chain B, AI only</span>
    </div>
  );
}

const SquareDot = (props: { cx?: number; cy?: number }) =>
  props.cx === undefined || props.cy === undefined ? <g /> : <rect x={props.cx - 3} y={props.cy - 3} width={6} height={6} fill={B} />;

type Key = "root_similarity" | "number_retention" | "words" | "new_numbers_rate";

const CHARTS: { key: Key; title: string; note: string; pct: boolean }[] = [
  { key: "root_similarity", title: "Wording kept from the original", note: "", pct: true },
  { key: "number_retention", title: "Numbers kept from the original", note: "", pct: true },
  { key: "new_numbers_rate", title: "Hops adding a new number", note: "", pct: true },
  { key: "words", title: "Average words per hop", note: "", pct: false },
];

export default function StatsView({ meta }: { meta: Meta | null }) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.stats().then(setStats).catch((e) => setError(String(e.message ?? e))); }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!stats) return <p className="empty">Loading the drift figures…</p>;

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
    <div className="page stats">
      <div className="stats-head">
        <h1>Drift by hop</h1>
        <span className="byline num">{total} hops · {meta?.report.complete_chains ?? "–"} chains · {labelled} flagged</span>
      </div>
      <SeriesKey />
      <div className="charts">
        {CHARTS.map((c) => (
          <div className="chart" key={c.key}>
            <h2>{c.title}</h2>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={hops} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="hop" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
                <YAxis tickFormatter={fmt(c.pct)} tick={AXIS} tickLine={false} axisLine={false} domain={c.pct ? [0, 1] : ["auto", "auto"]} />
                <Tooltip formatter={(v: number) => fmt(c.pct)(v)} />
                <Line name="Chain A, team member first" dataKey={`A_${c.key}`} stroke={A} strokeWidth={2} dot={{ r: 3, fill: A, strokeWidth: 0 }} isAnimationActive={false} />
                <Line name="Chain B, AI only" dataKey={`B_${c.key}`} stroke={B} strokeWidth={2} strokeDasharray="5 3" dot={<SquareDot />} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ))}
        <div className="chart">
          <h2>Wording kept, by model</h2>
          <p><span className="key-dot" style={{ background: A }} />Vs original <span className="key-dot" style={{ background: GREY }} />Vs previous hop</p>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={models} margin={{ top: 8, right: 12, bottom: 0, left: -8 }} barGap={2}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="model" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
              <YAxis tickFormatter={fmt(true)} tick={AXIS} tickLine={false} axisLine={false} domain={[0, 1]} />
              <Tooltip formatter={(v: number) => fmt(true)(v)} cursor={{ fill: GRID }} />
              <Bar name="Vs original" dataKey="root_similarity" fill={A} radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar name="Vs message given" dataKey="parent_similarity" fill={GREY} radius={[2, 2, 0, 0]} isAnimationActive={false} />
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
