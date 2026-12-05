import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api, type Results } from "../api";
import { SERIES } from "../colour";

/* Ko Ko's fixed-split results: 150 test messages from 15 passages, four-warning macro F1 unless stated. */

const GRID = "rgba(29, 35, 41, .08)", INK2 = "#4b535b", GREY = "#a3a7ab";
const AXIS = { fontSize: 13, fill: "#646b72" };
const MODEL: Record<string, string> = {
  tfidf_message_lr: "TF-IDF + LR", sbert_message_lr: "SBERT + LR", sbert_cosine: "SBERT cosine",
  nli_zeroshot: "NLI (zero-shot)", alignscore: "AlignScore", deberta_ft: "Fine-tuned DeBERTa",
};
const FLAG: Record<string, string> = {
  parent_contradiction: "Contradiction vs previous", parent_addition: "Addition vs previous",
  root_contradiction: "Contradiction vs original", root_addition: "Addition vs original",
};
/* F1 to 4 decimals, as the report's tables give it (V7 0.3965 vs V6 0.3834). */
const f3 = (v: number | null | undefined) => (v == null ? "–" : v.toFixed(4));
const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}`;

/** Paired differences (both minus one reference) as dots with 95% interval whiskers around zero. */
function Forest({ rows: all }: { rows: NonNullable<Results["paired"]> }) {
  // Zero-shot models judge each flag against its own reference, so both-vs-one is exactly 0 by design: one note, no rows.
  const flat = all.filter((r) => r.difference === 0 && r.ci95[0] === 0 && r.ci95[1] === 0);
  const rows = all.filter((r) => !flat.includes(r));
  const flatNames = [...new Set(flat.map((r) => (r.model ? MODEL[r.model] ?? r.model : r.label)))];
  const lo = Math.min(-0.2, ...rows.map((r) => r.ci95[0])), hi = Math.max(0.2, ...rows.map((r) => r.ci95[1]));
  const x = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  return (
    <div className="forest" role="table" aria-label="Both references minus one reference, with 95% intervals">
      {rows.map((r, i) => {
        const label = r.model
          ? `${MODEL[r.model] ?? r.model} · ${r.single_context === "parent" ? "previous-message flags" : "original flags"}`
          : r.label;
        const sig = r.ci95[0] > 0 || r.ci95[1] < 0;
        return (
          <div key={i} className={`forest-row${r.group === "ClaimDriftNet" ? " primary" : ""}`} role="row"
            title={`${label}: ${signed(r.difference)} [${signed(r.ci95[0])}, ${signed(r.ci95[1])}], ${r.messages} messages`}>
            <span className="forest-label" role="cell">{label}</span>
            <span className="forest-track" role="cell" aria-label={`${signed(r.difference)}, interval ${signed(r.ci95[0])} to ${signed(r.ci95[1])}`}>
              <i className="zero" style={{ left: x(0) }} />
              <i className="ci" style={{ left: x(r.ci95[0]), width: `calc(${x(r.ci95[1])} - ${x(r.ci95[0])})` }} />
              <i className={`pt${sig ? " sig" : ""}`} style={{ left: x(r.difference) }} />
            </span>
            <span className="forest-val num" role="cell">{signed(r.difference)}</span>
          </div>
        );
      })}
      <div className="forest-row forest-axis" aria-hidden>
        <span />
        <span className="forest-track">
          <span style={{ left: x(lo) }}>{signed(lo)}</span>
          <span style={{ left: x(0) }}>0</span>
          <span style={{ left: x(hi) }}>{signed(hi)}</span>
        </span>
        <span />
      </div>
      {flatNames.length > 0 && (
        <p className="note">{flatNames.join(", ")}: exactly 0 by design, because each judges a flag against its own reference only.</p>
      )}
    </div>
  );
}

export default function ResultsView() {
  const [r, setR] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.results().then(setR).catch((e) => setError(String(e.message ?? e))); }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!r) {
    return (
      <div className="dash" aria-busy="true">
        <span className="skeleton-line" style={{ width: 240, height: 22 }} />
        <div className="dash-grid results">{[0, 1, 2].map((i) => <div key={i} className="panel skeleton-block" />)}</div>
      </div>
    );
  }
  if (!r.available) return <p className="empty">No fixed-split results in <code>report/results/</code> yet.</p>;

  const versions = (r.versions ?? []).filter((v) => v.test_f1 != null);
  const best = versions.reduce((a, b) => ((b.test_f1 ?? 0) > (a.test_f1 ?? 0) ? b : a), versions[0]);
  const bestBaseline = versions.filter((v) => v.kind === "baseline").reduce((a, b) => ((b.test_f1 ?? 0) > (a?.test_f1 ?? 0) ? b : a), undefined as typeof versions[0] | undefined);
  const devPick = versions.filter((v) => v.dev_f1 != null).reduce((a, b) => ((b.dev_f1 ?? 0) > (a?.dev_f1 ?? 0) ? b : a), undefined as typeof versions[0] | undefined);
  const w = r.workload;
  const at = 30;
  const curve = w ? w.V7.map((v, i) => ({ n: i, V7: v, V6: w.V6[i], chance: +(i * w.positives / w.n).toFixed(2) })) : [];
  const attention = r.paired?.find((p) => p.group === "ClaimDriftNet");
  const shortName = (n: string) => n.replace("Best single baseline: ", "").replace(", parent only, seed 13", " (previous only)");

  return (
    <div className="dash">
      <div className="dash-head">
        <div className="dash-title">
          <h1>Results</h1>
          <span className="byline">ClaimDriftNet V1–V7 on the fixed test set: <span className="num">150</span> messages from
            <span className="num"> 15</span> passages, four-warning macro F1</span>
        </div>
        <div className="dash-tools facts-strip">
          {r.split && <span>Split <b className="num">{r.split.train}/{r.split.dev}/{r.split.test}</b> passages</span>}
          {r.corrections && <span><b className="num">{r.corrections.flags}</b> flags corrected on <b className="num">{r.corrections.messages}</b> messages</span>}
        </div>
      </div>

      <div className="dash-grid results">
        <section className="panel r-versions">
          <h2>Test F1 by version <span className="muted">dashed line: best single baseline</span></h2>
          <div className="plot">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={versions.map((v) => ({ ...v, label: shortName(v.name) }))} layout="vertical"
                margin={{ top: 4, right: 44, bottom: 0, left: 8 }} barCategoryGap="22%">
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" domain={[0, 0.5]} tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} tickFormatter={(v) => v.toFixed(1)} />
                <YAxis type="category" dataKey="label" tick={{ ...AXIS, fontSize: 12.5 }} tickLine={false} axisLine={false} width={230} interval={0} />
                <Tooltip formatter={(v: number) => v.toFixed(4)} cursor={{ fill: GRID }} />
                {bestBaseline && <ReferenceLine x={bestBaseline.test_f1!} stroke={INK2} strokeDasharray="4 3" />}
                <Bar dataKey="test_f1" name="Test F1" radius={[0, 4, 4, 0]} isAnimationActive={false}
                  label={{ position: "right", fontSize: 12.5, fill: INK2, formatter: (v: number) => v.toFixed(4) }}>
                  {versions.map((v, i) => (
                    <Cell key={i} fill={v.kind === "baseline" ? GREY : v.primary ? SERIES.A : "#9dc8f7"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel r-workload">
          <div className="panel-head">
            <h2>Review workload <span className="muted">test, highest warning first</span></h2>
            <div className="series-key">
              <span><svg viewBox="0 0 28 10" aria-hidden><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES.A} strokeWidth="2" /></svg>V7</span>
              <span><svg viewBox="0 0 28 10" aria-hidden><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES.B} strokeWidth="2" strokeDasharray="5 3" /></svg>V6</span>
              <span><svg viewBox="0 0 28 10" aria-hidden><line x1="0" y1="5" x2="28" y2="5" stroke={GREY} strokeWidth="2" strokeDasharray="2 3" /></svg>Random order</span>
            </div>
          </div>
          {w ? (
            <div className="plot">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curve} margin={{ top: 8, right: 16, bottom: 14, left: -8 }}>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="n" type="number" domain={[0, w.n]} ticks={[0, 30, 60, 90, 120, 150]} tick={AXIS} tickLine={false}
                    axisLine={{ stroke: GRID }} label={{ value: "Messages reviewed", position: "insideBottom", offset: -8, fontSize: 13, fill: "#646b72" }} />
                  <YAxis domain={[0, w.positives]} tick={AXIS} tickLine={false} axisLine={false} width={44} allowDecimals={false} />
                  <Tooltip labelFormatter={(n) => `${n} reviewed`} />
                  <ReferenceLine x={at} stroke={INK2} strokeDasharray="4 3"
                    label={{ value: `${at} reviews: V7 ${w.V7[at]}, V6 ${w.V6[at]}`, position: "insideTopLeft", fontSize: 12.5, fill: INK2 }} />
                  <Line dataKey="chance" name="Random order" stroke={GREY} strokeDasharray="2 3" strokeWidth={1.5} dot={false} isAnimationActive={false} />
                  <Line dataKey="V6" name="V6" stroke={SERIES.B} strokeDasharray="5 3" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line dataKey="V7" name="V7" stroke={SERIES.A} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : <p className="note">No review scores found.</p>}
        </section>

        <section className="panel r-paired">
          <h2>Does a second reference help? <span className="muted">both references minus one, later hops, 95% interval</span></h2>
          {r.paired?.length ? <Forest rows={r.paired} /> : <p className="note">No paired comparisons found.</p>}
        </section>

        <aside className="panel p-side">
          <h2>At a glance</h2>
          <ul className="findings">
            {best && <li><b>{best.name}</b> has the best test F1, <span className="num">{f3(best.test_f1)}</span>
              {bestBaseline && <>, against <span className="num">{f3(bestBaseline.test_f1)}</span> for the best single baseline</>}.</li>}
            {r.v7_vs_v6 && <li><b>V7 vs V6</b> <span className="num">{signed(r.v7_vs_v6.difference)}</span> F1; the 95% interval
              <span className="num"> [{signed(r.v7_vs_v6.ci95[0])}, {signed(r.v7_vs_v6.ci95[1])}]</span>{r.v7_vs_v6.ci95[0] <= 0 ? " includes zero" : ""}.</li>}
            {w && <li><b>{at} reviews</b> find <span className="num">{w.V7[at]} of {w.positives}</span> drifted test messages with V7,
              <span className="num"> {w.V6[at]}</span> with V6, about <span className="num">{Math.round(at * w.positives / w.n)}</span> in random order.</li>}
            {devPick && <li><b>{devPick.name}</b> led on development (<span className="num">{f3(devPick.dev_f1)}</span>) but scored
              <span className="num"> {f3(devPick.test_f1)}</span> on test: development did not reliably pick the best model.</li>}
            {attention && <li><b>Second reference:</b> V7's attention model scored <span className="num">{signed(attention.difference)}</span> F1
              with both references than with one; the interval includes zero.</li>}
            {r.v7_without_hop4 != null && <li><b>Without hop 4</b> V7 still scores <span className="num">{f3(r.v7_without_hop4)}</span>.</li>}
          </ul>

          {r.v7_flags && (
            <>
              <h2 className="side-gap">V7 on each warning</h2>
              <table className="auroc auroc--compact">
                <thead><tr><th scope="col">Warning</th><th scope="col">Caught</th><th scope="col">False alarms</th><th scope="col">F1</th></tr></thead>
                <tbody>
                  {Object.entries(r.v7_flags).map(([k, v]) => (
                    <tr key={k}><th scope="row">{FLAG[k] ?? k}</th>
                      <td className="num">{v.caught} of {v.caught + v.missed}</td><td className="num">{v.false_alarms}</td><td className="num">{v.f1.toFixed(3)}</td></tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          <p className="note">Source: Ko Ko's <code>report/results/</code>. The same 15 test passages were used throughout
            development, so these gains need confirming on new passages.</p>
        </aside>
      </div>
    </div>
  );
}
