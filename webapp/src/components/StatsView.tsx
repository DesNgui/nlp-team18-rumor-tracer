import { useEffect, useState } from "react";
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar, LabelList,
} from "recharts";
import { api, type BaselineContext, type ChangeKind, type Meta, type Stats } from "../api";
import { KIND_LABEL, SERIES, STATUS, STATUS_ORDER } from "../colour";

const GRID = "rgba(29, 35, 41, .08)", INK2 = "#4b535b", GREY = "#a3a7ab";
const AXIS = { fontSize: 13, fill: "#646b72" };
const HOPS = [1, 2, 3, 4, 5];
const KINDS: ChangeKind[] = ["contradiction", "addition", "omission"];
const CTX: BaselineContext[] = ["parent", "root", "both"];
const CTX_LABEL: Record<BaselineContext, string> = { parent: "Previous", root: "Original", both: "Both" };
const CHAIN_LABEL = { A: "Chain A, team member first", B: "Chain B, AI only" } as const;

type Row = Record<string, number | null | string>;
const fmt = (p: boolean) => (v: number) => (p ? `${Math.round(v * 100)}%` : `${Math.round(v)}`);

function SeriesKey() {
  return (
    <div className="series-key" aria-label="Series">
      <span><svg viewBox="0 0 28 10" aria-hidden><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES.A} strokeWidth="2" /><circle cx="14" cy="5" r="4" fill={SERIES.A} /></svg>{CHAIN_LABEL.A}</span>
      <span><svg viewBox="0 0 28 10" aria-hidden><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES.B} strokeWidth="2" strokeDasharray="5 3" /><rect x="10" y="1" width="8" height="8" fill={SERIES.B} /></svg>{CHAIN_LABEL.B}</span>
    </div>
  );
}

const SquareDot = (props: { cx?: number; cy?: number }) =>
  props.cx === undefined || props.cy === undefined ? <g /> : <rect x={props.cx - 4} y={props.cy - 4} width={8} height={8} fill={SERIES.B} stroke="#fff" strokeWidth={1.5} />;

/** Direct label at the last point of a line ("A" / "B"), in text ink, so identity is never colour alone. */
/* A sits just above its end point and B just below, so equal end values never collide. */
const EndLabel = (name: "A" | "B") => (props: { x?: number | string; y?: number | string; index?: number }) =>
  props.index === HOPS.length - 1 && props.x != null && props.y != null
    ? <text x={Number(props.x) + 8} y={Number(props.y) + (name === "A" ? -4 : 14)} fontSize={13} fontWeight={600} fill={INK2}>{name}</text> : <g />;

function ABChart({ title, data, k, pct }: { title: string; data: Row[]; k: string; pct: boolean }) {
  return (
    <div className="viz">
      <h3>{title}</h3>
      <div className="plot">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 22, bottom: 0, left: -10 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="hop" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
            <YAxis tickFormatter={fmt(pct)} tick={AXIS} tickLine={false} axisLine={false} domain={pct ? [0, 1] : ["auto", "auto"]} width={44} />
            <Tooltip formatter={(v: number) => fmt(pct)(v)} />
            <Line name="Chain A" dataKey={`A_${k}`} stroke={SERIES.A} strokeWidth={2} dot={{ r: 4, fill: SERIES.A, stroke: "#fff", strokeWidth: 1.5 }} isAnimationActive={false}>
              <LabelList content={EndLabel("A")} />
            </Line>
            <Line name="Chain B" dataKey={`B_${k}`} stroke={SERIES.B} strokeWidth={2} strokeDasharray="5 3" dot={<SquareDot />} isAnimationActive={false}>
              <LabelList content={EndLabel("B")} />
            </Line>
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/** Short, computed statements about the current data; nothing here is hand-written. */
function findings(stats: Stats) {
  const row = (c: "A" | "B", hop: number) => stats.by_hop.find((r) => r.chain_label === c && r.hop === hop);
  // differs from the original = at least one root flag = new or inherited (corrected hops match the original)
  const off = (c: "A" | "B", hop: number) => { const k = row(c, hop)?.change_counts; return k ? k.new + k.inherited : 0; };
  const n = (c: "A" | "B", hop: number) => row(c, hop)?.n ?? 0;
  const out: { lead: string; text: string }[] = [];

  // the hop where drift from the original jumps most (both chains together)
  let best = { hop: 0, from: 0, to: 0, total: 0 };
  for (let h = 2; h <= 5; h++) {
    const from = off("A", h - 1) + off("B", h - 1), to = off("A", h) + off("B", h);
    if (to - from > best.to - best.from) best = { hop: h, from, to, total: n("A", h) + n("B", h) };
  }
  if (best.hop) out.push({ lead: `Hop ${best.hop}`, text: `${best.to} of ${best.total} retellings differ from the original, up from ${best.from} at hop ${best.hop - 1}.` });

  out.push({ lead: "Hop 1", text: `${off("A", 1)} of ${n("A", 1)} team-member retellings already differ from the original, against ${off("B", 1)} of ${n("B", 1)} in the AI-only chains.` });

  const last = (["A", "B"] as const).flatMap((c) => KINDS.map((k) => ({ c, k, v: row(c, 5)?.flag_rates?.[`root_${k}`] ?? null })));
  const top = last.filter((x) => x.v != null).sort((a, b) => b.v! - a.v!)[0];
  if (top) out.push({ lead: KIND_LABEL[top.k], text: `is the most common change: ${Math.round(top.v! * 100)}% of hop-5 retellings in Chain ${top.c} have it against the original.` });

  const bl = stats.baselines;
  if (bl?.auroc.length) {
    const both = bl.auroc.filter((x) => x.context === "both" && x.mean_auroc != null).sort((a, b) => b.mean_auroc! - a.mean_auroc!)[0];
    if (both) {
      const p = bl.auroc.find((x) => x.model === both.model && x.context === "parent")?.mean_auroc;
      const r = bl.auroc.find((x) => x.model === both.model && x.context === "root")?.mean_auroc;
      out.push({ lead: both.name, text: `detects best: mean AUROC ${both.mean_auroc!.toFixed(3)} with both references` +
        (p != null && r != null ? `, against ${p.toFixed(3)} previous only and ${r.toFixed(3)} original only.` : ".") });
    }
  }
  return out;
}

export default function StatsView({ meta }: { meta: Meta | null }) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"flags" | "text">("flags");
  const [ref, setRef] = useState<"parent" | "root">("root");
  useEffect(() => { api.stats().then(setStats).catch((e) => setError(String(e.message ?? e))); }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!stats) {
    return (
      <div className="dash" aria-busy="true">
        <span className="skeleton-line" style={{ width: 240, height: 22 }} />
        <div className="dash-grid flags">{[0, 1, 2].map((i) => <div key={i} className="panel skeleton-block" />)}</div>
      </div>
    );
  }

  const row = (c: "A" | "B", hop: number) => stats.by_hop.find((r) => r.chain_label === c && r.hop === hop);
  const data: Row[] = HOPS.map((hop) => {
    const out: Row = { hop: `Hop ${hop}` };
    (["A", "B"] as const).forEach((c) => {
      const r = row(c, hop);
      if (!r) return;
      out[`${c}_root_similarity`] = r.root_similarity; out[`${c}_number_retention`] = r.number_retention;
      out[`${c}_new_numbers_rate`] = r.new_numbers_rate; out[`${c}_words`] = r.words;
      Object.entries(r.flag_rates ?? {}).forEach(([f, v]) => { out[`${c}_${f}`] = v; });
    });
    return out;
  });
  const statusData = (c: "A" | "B") => HOPS.map((hop) => ({ hop: `Hop ${hop}`, ...row(c, hop)?.change_counts }));
  const models = stats.by_model.map((m) => ({ model: m.model, root_similarity: m.root_similarity, parent_similarity: m.parent_similarity }));
  const labelled = stats.by_hop.reduce((t, r) => t + r.n_labelled, 0);
  const total = stats.by_hop.reduce((t, r) => t + r.n, 0);
  const warnings = meta?.report.warnings ?? [];
  const bl = stats.baselines;
  const cell = (model: string, c: BaselineContext) => bl?.auroc.find((x) => x.model === model && x.context === c);
  const best = (c: BaselineContext) => Math.max(...(bl?.models ?? []).map((m) => cell(m.model, c)?.mean_auroc ?? 0));

  return (
    <div className="dash">
      <div className="dash-head">
        <div className="dash-title">
          <h1>Drift by hop</h1>
          <span className="byline num">{total} hops · {meta?.report.complete_chains ?? "–"} chains · {labelled} flagged by the team</span>
        </div>
        <div className="tabs" role="tablist" aria-label="Measures">
          <button role="tab" aria-selected={tab === "flags"} onClick={() => setTab("flags")}>Team flags</button>
          <button role="tab" aria-selected={tab === "text"} onClick={() => setTab("text")}>Text measures</button>
        </div>
        <div className="dash-tools">
          <SeriesKey />
          {tab === "flags" && (
            <div className="seg seg--sm" role="group" aria-label="Flags compared with">
              <button aria-pressed={ref === "parent"} onClick={() => setRef("parent")}>Vs previous</button>
              <button aria-pressed={ref === "root"} onClick={() => setRef("root")}>Vs original</button>
            </div>
          )}
        </div>
      </div>

      {tab === "flags" ? (
        <div className="dash-grid flags" role="tabpanel" aria-label="Team flags">
          <section className="panel p-rates">
            <h2>Flag rate by hop <span className="muted">{ref === "parent" ? "vs previous hop" : "vs original"}</span></h2>
            <div className="viz-row viz-row--3">
              {KINDS.map((k) => <ABChart key={k} title={KIND_LABEL[k]} data={data} k={`${ref}_${k}`} pct />)}
            </div>
          </section>

          <section className="panel p-status">
            <div className="panel-head">
              <h2>Change status by hop</h2>
              <div className="series-key" aria-label="Change status">
                {STATUS_ORDER.map((s) => <span key={s}><i className="key-dot" style={{ background: STATUS[s].colour }} />{STATUS[s].label}</span>)}
              </div>
            </div>
            <div className="viz-row viz-row--2">
              {(["A", "B"] as const).map((c) => (
                <div className="viz" key={c}>
                  <h3>{CHAIN_LABEL[c]}</h3>
                  <div className="plot">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={statusData(c)} margin={{ top: 8, right: 8, bottom: 0, left: -10 }} barCategoryGap="24%">
                        <CartesianGrid stroke={GRID} vertical={false} />
                        <XAxis dataKey="hop" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
                        <YAxis tick={AXIS} tickLine={false} axisLine={false} allowDecimals={false} width={44} />
                        <Tooltip cursor={{ fill: GRID }} />
                        {STATUS_ORDER.map((s) => (
                          <Bar key={s} name={STATUS[s].label} dataKey={s} stackId="s" fill={STATUS[s].colour}
                            stroke="#fff" strokeWidth={2} isAnimationActive={false} />
                        ))}
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <aside className="panel p-side">
            <h2>At a glance</h2>
            <ul className="findings">
              {findings(stats).map((f, i) => <li key={i}><b>{f.lead}</b> {f.text}</li>)}
            </ul>

            <h2 className="side-gap">Baseline detection</h2>
            {bl && bl.auroc.length ? (
              <>
                <table className="auroc auroc--compact">
                  <caption className="sr-only">Mean AUROC over the six team flags by references given</caption>
                  <thead><tr><th scope="col">Model</th>{CTX.map((c) => <th key={c} scope="col">{CTX_LABEL[c]}</th>)}</tr></thead>
                  <tbody>
                    {bl.models.map((m) => (
                      <tr key={m.model}>
                        <th scope="row">{m.name}</th>
                        {CTX.map((c) => {
                          const x = cell(m.model, c);
                          return (
                            <td key={c} className={x?.mean_auroc != null && x.mean_auroc === best(c) ? "top" : ""}
                              title={x?.ci95 ? `95% interval ${x.ci95[0].toFixed(3)}–${x.ci95[1].toFixed(3)}` : undefined}>
                              <span className="num">{x?.mean_auroc != null ? x.mean_auroc.toFixed(3) : "–"}</span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="note">Mean AUROC over the six flags, by the references each model was given. Hover a value for its
                  95% interval. Run <code>{bl.run}</code>.</p>
              </>
            ) : (
              <p className="note">No evaluated run yet. Run <code>rumor_tracer score</code>, then <code>eval</code>.</p>
            )}

            {warnings.length > 0 && (
              <>
                <h2 className="side-gap">Data checks</h2>
                <ul className="findings">{warnings.map((w, i) => <li key={i}><b>{w.where}</b> {w.message}</li>)}</ul>
              </>
            )}
          </aside>
        </div>
      ) : (
        <div className="dash-grid text" role="tabpanel" aria-label="Text measures">
          <section className="panel"><ABChart title="Wording kept from the original" data={data} k="root_similarity" pct /></section>
          <section className="panel"><ABChart title="Numbers kept from the original" data={data} k="number_retention" pct /></section>
          <section className="panel"><ABChart title="Hops adding a new number" data={data} k="new_numbers_rate" pct /></section>
          <section className="panel"><ABChart title="Average words per hop" data={data} k="words" pct={false} /></section>
          <section className="panel span-2">
            <div className="viz">
              <div className="panel-head">
                <h3>Wording kept, by retelling model</h3>
                <div className="series-key"><span><i className="key-dot" style={{ background: INK2 }} />Vs original</span><span><i className="key-dot" style={{ background: GREY }} />Vs previous hop</span></div>
              </div>
              <div className="plot">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={models} margin={{ top: 8, right: 12, bottom: 0, left: -10 }} barGap={2}>
                    <CartesianGrid stroke={GRID} vertical={false} />
                    <XAxis dataKey="model" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
                    <YAxis tickFormatter={fmt(true)} tick={AXIS} tickLine={false} axisLine={false} domain={[0, 1]} width={44} />
                    <Tooltip formatter={(v: number) => fmt(true)(v)} cursor={{ fill: GRID }} />
                    <Bar name="Vs original" dataKey="root_similarity" fill={INK2} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar name="Vs previous hop" dataKey="parent_similarity" fill={GREY} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
