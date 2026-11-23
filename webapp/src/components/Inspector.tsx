import { useEffect, useState } from "react";
import { api, type HopDetail, type Meta, type NumberCheck, type ScoreResult, type Segment } from "../api";
import { pct } from "../colour";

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

function Numbers({ check }: { check: NumberCheck }) {
  if (!check.reference_numbers.length && !check.new.length) {
    return <p className="note">No numbers in either text.</p>;
  }
  return (
    <>
      <div className="row-label">Kept ({check.kept.length} of {check.reference_numbers.length})</div>
      <div className="chips">{check.kept.map((n) => <span className="chip kept" key={n}>{n}</span>)}
        {!check.kept.length && <span className="note">none</span>}</div>
      {check.dropped.length > 0 && <>
        <div className="row-label">Dropped</div>
        <div className="chips">{check.dropped.map((n) => <span className="chip dropped" key={n}>{n}</span>)}</div>
      </>}
      {check.new.length > 0 && <>
        <div className="row-label">New in this hop</div>
        <div className="chips">{check.new.map((n) => <span className="chip new" key={n}>{n}</span>)}</div>
      </>}
    </>
  );
}

const FLAG_ROWS = [
  ["contradiction", "Contradicts"],
  ["addition", "Adds unsupported fact"],
  ["omission", "Drops a fact"],
] as const;

function FlagCell({ v }: { v: 0 | 1 | null | undefined }) {
  if (v === 1) return <td className="yes">yes</td>;
  if (v === 0) return <td className="no">no</td>;
  return <td className="blank">–</td>;
}

export default function Inspector({ rowId, meta, onClose }: { rowId: string; meta: Meta | null; onClose: () => void }) {
  const [hop, setHop] = useState<HopDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ref, setRef] = useState<Ref>("parent");
  const [showDeleted, setShowDeleted] = useState(true);
  const [score, setScore] = useState<ScoreResult | null>(null);
  const scorerName = meta?.scorers[0]?.name ?? "number_heuristic";

  useEffect(() => {
    setHop(null); setScore(null); setError(null);
    api.hop(rowId).then(setHop).catch((e) => setError(String(e.message ?? e)));
    api.score(rowId, scorerName).then(setScore).catch(() => setScore(null));
  }, [rowId, scorerName]);

  if (error) return <aside className="inspector"><p className="error">{error}</p></aside>;
  if (!hop) return <aside className="inspector"><p className="empty">Loading hop…</p></aside>;

  const labelled = Object.values(hop.labels).some((v) => v !== null);
  const who = hop.author === "human" ? "Retold by a team member" : `${hop.model_version}`;
  const scorer = meta?.scorers.find((s) => s.name === scorerName);

  return (
    <aside className="inspector" aria-label={`Hop ${hop.hop} details`}>
      <header>
        <button className="close" onClick={onClose} aria-label="Close details">×</button>
        <h2>Chain {hop.chain_label}, hop {hop.hop}</h2>
        <div className="sub">{who}, {hop.child_words} words
          {hop.words_vs_parent !== null && ` (${hop.words_vs_parent > 0 ? "+" : ""}${pct(hop.words_vs_parent)} vs previous)`}
        </div>
      </header>

      <section>
        <div className="seg" role="group" aria-label="Compare against">
          <button aria-pressed={ref === "parent"} onClick={() => setRef("parent")}>Compare with previous hop</button>
          <button aria-pressed={ref === "root"} onClick={() => setRef("root")}>Compare with original</button>
        </div>
        <Diff segments={ref === "parent" ? hop.diff_vs_parent : hop.diff_vs_root} showDeleted={showDeleted} />
        <div className="diff-key">
          <span><ins style={{ background: "var(--insert-bg)", color: "var(--insert-fg)", textDecoration: "none" }}>new wording</ins></span>
          <label><input type="checkbox" checked={showDeleted} onChange={(e) => setShowDeleted(e.target.checked)} />
            show removed wording</label>
        </div>
      </section>

      <section>
        <h3>Numbers, compared with the {ref === "parent" ? "previous hop" : "original"}</h3>
        <Numbers check={ref === "parent" ? hop.numbers_vs_parent : hop.numbers_vs_root} />
      </section>

      <section>
        <h3>Team flags</h3>
        <table className="flags">
          <thead><tr><th /><th>vs previous</th><th>vs original</th></tr></thead>
          <tbody>
            {FLAG_ROWS.map(([k, label]) => (
              <tr key={k}><td>{label}</td><FlagCell v={hop.labels[`parent_${k}`]} /><FlagCell v={hop.labels[`root_${k}`]} /></tr>
            ))}
          </tbody>
        </table>
        {!labelled && <p className="note">Not flagged yet. Flags appear here after the next sheet import.</p>}
        {hop.notes && <p className="note">Note: {hop.notes}</p>}
      </section>

      {score && (
        <section>
          <h3>Automatic check: {scorer?.name.replace("_", " ")}</h3>
          <table className="flags">
            <thead><tr><th /><th>vs previous</th><th>vs original</th></tr></thead>
            <tbody>
              {(["contradiction", "unsupported_addition", "omission"] as const).map((k) => (
                <tr key={k}><td>{k.replace("_", " ")}</td>
                  <td>{score.parent[k] === null || score.parent[k] === undefined ? "–" : score.parent[k]!.toFixed(2)}</td>
                  <td>{score.root[k] === null || score.root[k] === undefined ? "–" : score.root[k]!.toFixed(2)}</td></tr>
              ))}
            </tbody>
          </table>
          {scorer && <p className="note">{scorer.description}</p>}
        </section>
      )}

      <section>
        <h3>What this hop was given</h3>
        {hop.prompt_template
          ? <pre className="prompt">{hop.prompt_template.replace("{parent_text}", "[the previous hop's message]")}</pre>
          : <p className="note">A team member read the original and retold it in their own words.</p>}
        <p className="note">Row {hop.row_id} in the chain log, status {hop.status || "–"}</p>
      </section>
    </aside>
  );
}
