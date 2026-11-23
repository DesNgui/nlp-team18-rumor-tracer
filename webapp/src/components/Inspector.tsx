import { useEffect, useRef, useState } from "react";
import { api, type HopDetail, type Meta, type ScoreResult, type SeedDetail, type Segment } from "../api";
import { pct } from "../colour";
import FactTracker from "./FactTracker";

type Ref = "parent" | "root";

function Diff({ segments, showDeleted }: { segments: Segment[]; showDeleted: boolean }) {
  return (
    <div className={`diff${showDeleted ? "" : " hide-del"}`}>
      {segments.map((s, i) =>
        s.op === "insert" ? <ins key={i}>{s.text}</ins>
          : s.op === "delete" ? <del key={i}>{s.text}</del>
            : <span key={i}>{s.text}</span>)}
    </div>
  );
}

const FLAG_ROWS = [
  ["contradiction", "Contradicts"],
  ["addition", "Adds a fact"],
  ["omission", "Drops a fact"],
] as const;

function FlagCell({ v }: { v: 0 | 1 | null | undefined }) {
  if (v === 1) return <td className="yes">Yes</td>;
  if (v === 0) return <td className="no">No</td>;
  return <td className="blank">–</td>;
}

const CloseIcon = () => (
  <svg viewBox="0 0 14 14" aria-hidden><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
);

/** Right drawer over the graph: one hop compared with the hop before it and with the original. */
export default function Inspector({ rowId, detail, meta, onClose }: {
  rowId: string; detail: SeedDetail; meta: Meta | null; onClose: () => void;
}) {
  const [hop, setHop] = useState<HopDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ref, setRef] = useState<Ref>("parent");
  const [showDeleted, setShowDeleted] = useState(true);
  const [score, setScore] = useState<ScoreResult | null>(null);
  const scorerName = meta?.scorers[0]?.name ?? "number_heuristic";
  const closeBtn = useRef<HTMLButtonElement | null>(null);
  const isRoot = rowId === "root";

  useEffect(() => { closeBtn.current?.focus(); }, [rowId]);

  useEffect(() => {
    setHop(null); setScore(null); setError(null);
    if (isRoot) return;
    api.hop(rowId).then(setHop).catch((e) => setError(String(e.message ?? e)));
    api.score(rowId, scorerName).then(setScore).catch(() => setScore(null));
  }, [rowId, scorerName, isRoot]);

  const shell = (title: string, sub: React.ReactNode, body: React.ReactNode) => (
    <aside className="drawer drawer--right open inspector" aria-label={title}>
      <header className="drawer-head">
        <div>
          <h2>{title}</h2>
          {sub && <div className="sub">{sub}</div>}
        </div>
        <button ref={closeBtn} className="btn btn--secondary btn--icon" onClick={onClose} aria-label="Close details"><CloseIcon /></button>
      </header>
      <div className="drawer-body">{body}</div>
    </aside>
  );

  if (isRoot) {
    const s = detail.source;
    return shell("Original passage", <span className="num">{s.root_words} words</span>,
      <section><p className="passage">{s.root_text}</p></section>);
  }
  if (error) return shell("Hop", null, <p className="error">{error}</p>);
  if (!hop) return shell("Loading hop", null, null);

  const labelled = Object.values(hop.labels).some((v) => v !== null);
  const who = hop.author === "human" ? "Team member" : hop.model_version;
  const scorer = meta?.scorers.find((s) => s.name === scorerName);

  return shell(`Chain ${hop.chain_label}, hop ${hop.hop}`,
    <>{who} · <span className="num">{hop.child_words} words</span>
      {hop.words_vs_parent !== null && <span className="num">{` (${hop.words_vs_parent > 0 ? "+" : ""}${pct(hop.words_vs_parent)})`}</span>}</>,
    <>
      <section>
        <div className="seg" role="group" aria-label="Compare with">
          <button aria-pressed={ref === "parent"} onClick={() => setRef("parent")}>Vs previous hop</button>
          <button aria-pressed={ref === "root"} onClick={() => setRef("root")}>Vs original</button>
        </div>
        <FactTracker text={hop.child_text} cmp={ref === "parent" ? hop.facts_vs_parent : hop.facts_vs_root}
          against={ref === "parent" ? "previous hop" : "original"} />
      </section>

      <section>
        <h3>Team flags</h3>
        {labelled ? (
          <table className="flags">
            <thead><tr><th><span className="sr-only">Flag</span></th><th>Vs previous</th><th>Vs original</th></tr></thead>
            <tbody>
              {FLAG_ROWS.map(([k, label]) => (
                <tr key={k}><td>{label}</td><FlagCell v={hop.labels[`parent_${k}`]} /><FlagCell v={hop.labels[`root_${k}`]} /></tr>
              ))}
            </tbody>
          </table>
        ) : <p className="note">Not flagged yet.</p>}
        {hop.notes && <p className="note">{hop.notes}</p>}
      </section>

      <details className="more">
        <summary>Word-level changes</summary>
        <Diff segments={ref === "parent" ? hop.diff_vs_parent : hop.diff_vs_root} showDeleted={showDeleted} />
        <div className="diff-key">
          <span className="swatch"><i className="sw-new" />Added</span>
          <span className="swatch"><i className="sw-del" />Removed</span>
          <label><input type="checkbox" checked={showDeleted} onChange={(e) => setShowDeleted(e.target.checked)} />Show removed</label>
        </div>
      </details>

      <details className="more">
        <summary>Prompt and automatic check</summary>
        {hop.prompt_template
          ? <pre className="prompt">{hop.prompt_template.replace("{parent_text}", "[previous hop]")}</pre>
          : <p className="note">Retold by a team member from the original.</p>}
        {score && (
          <table className="flags">
            <thead><tr><th>{scorer?.name.replace(/_/g, " ") ?? "Score"}</th><th>Vs previous</th><th>Vs original</th></tr></thead>
            <tbody>
              {(["contradiction", "unsupported_addition", "omission"] as const).map((k) => (
                <tr key={k}><td>{(k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, " ")}</td>
                  <td>{score.parent[k] == null ? "–" : score.parent[k]!.toFixed(2)}</td>
                  <td>{score.root[k] == null ? "–" : score.root[k]!.toFixed(2)}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </details>
    </>);
}
