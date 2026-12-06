import { useEffect, useRef, useState } from "react";
import { api, type BaselineModel, type ChangeKind, type HopDetail, type SeedDetail, type Segment } from "../api";
import { KIND_LABEL, STATUS, pct } from "../colour";
import BaselineScores from "./BaselineScores";
import FactTracker from "./FactTracker";
import { ClaimsSection, CorrectionNote, SplitTag, V7Section } from "./FinalSections";

type Ref = "parent" | "root";
const KINDS: ChangeKind[] = ["contradiction", "addition", "omission"];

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

function Flag({ v }: { v: 0 | 1 | null | undefined }) {
  if (v === 1) return <td className="yes">Yes</td>;
  if (v === 0) return <td className="no">No</td>;
  return <td className="blank">–</td>;
}

const CloseIcon = () => (
  <svg viewBox="0 0 14 14" aria-hidden><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
);

/** Team flags as change status: what happened at this hop, per change type. */
function ChangeSection({ hop }: { hop: HopDetail }) {
  const overall = hop.change?.overall;
  if (!overall) return <p className="note">Not flagged yet.</p>;
  return (
    <>
      <p className="status-line">
        <span className={`status-chip ${overall}`}>{STATUS[overall].label}</span>
        <span className="note">{STATUS[overall].tip}.</span>
      </p>
      <table className="flags">
        <thead><tr><th><span className="sr-only">Change</span></th><th>Vs previous</th><th>Vs original</th><th>Status</th></tr></thead>
        <tbody>
          {KINDS.map((k) => {
            const s = hop.change.by_kind[k];
            return (
              <tr key={k}>
                <td>{KIND_LABEL[k]}</td>
                <Flag v={hop.labels[`parent_${k}`]} /><Flag v={hop.labels[`root_${k}`]} />
                <td>{s ? <span className={`status-text ${s}`}>{STATUS[s].label}</span> : "–"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {hop.notes && <p className="note">{hop.notes}</p>}
    </>
  );
}

/** Right drawer over the graph: one hop compared with the hop before it and with the original.
 *  Team hops are fetched by row id; a submitted chain passes its hop in `provided`. */
export default function Inspector({ rowId, detail, onClose, provided, baselineModels, run }: {
  rowId: string;
  detail: SeedDetail;
  onClose: () => void;
  provided?: HopDetail;
  baselineModels: BaselineModel[];
  run?: string | null;
}) {
  const [fetched, setFetched] = useState<HopDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ref, setRef] = useState<Ref>("parent");
  const [showDeleted, setShowDeleted] = useState(true);
  const closeBtn = useRef<HTMLButtonElement | null>(null);
  const isRoot = rowId === "root";
  const hop = provided ?? fetched;

  useEffect(() => { closeBtn.current?.focus(); }, [rowId]);

  useEffect(() => {
    setFetched(null); setError(null);
    if (isRoot || provided) return;
    api.hop(rowId).then(setFetched).catch((e) => setError(String(e.message ?? e)));
  }, [rowId, isRoot, provided]);

  const shell = (title: string, sub: React.ReactNode, body: React.ReactNode) => (
    <aside className="drawer drawer--right open inspector" aria-label={title} aria-busy={!body}>
      <header className="drawer-head">
        <div>
          <h2>{title}</h2>
          {sub && <div className="sub">{sub}</div>}
        </div>
        <button ref={closeBtn} className="btn btn--secondary btn--icon" onClick={onClose} aria-label="Close details"><CloseIcon /></button>
      </header>
      <div className="drawer-body">{body ?? (
        <section className="skeleton" aria-hidden>
          <span className="skeleton-line" style={{ width: "60%" }} />
          {[92, 100, 96, 88, 98, 70].map((w, i) => <span key={i} className="skeleton-line" style={{ width: `${w}%` }} />)}
        </section>
      )}</div>
    </aside>
  );

  if (isRoot) {
    const s = detail.source;
    return shell("Original message", <span className="num">{s.root_words} words</span>,
      <section><p className="passage">{s.root_text}</p></section>);
  }
  if (error) return shell("Hop", null, <p className="error">{error}</p>);
  if (!hop) return shell("Loading hop", null, null);

  const submitted = hop.chain_label === "U";
  const who = hop.author === "human" ? "Team member" : submitted ? (hop.model_version || "") : hop.model_version;
  const title = submitted ? `Retelling ${hop.hop}` : `Chain ${hop.chain_label}, hop ${hop.hop}`;

  return shell(title,
    <>{!submitted && <><SplitTag split={hop.split} /> </>}{who && <>{who} · </>}<span className="num">{hop.child_words} words</span>
      {hop.words_vs_parent !== null && <span className="num">{` (${hop.words_vs_parent > 0 ? "+" : ""}${pct(hop.words_vs_parent)})`}</span>}</>,
    <>
      <section id="sec-facts">
        <div className="seg" role="group" aria-label="Compare with">
          <button aria-pressed={ref === "parent"} onClick={() => setRef("parent")}>Vs previous</button>
          <button aria-pressed={ref === "root"} onClick={() => setRef("root")}>Vs original</button>
        </div>
        <FactTracker text={hop.child_text} cmp={ref === "parent" ? hop.facts_vs_parent : hop.facts_vs_root}
          against={ref === "parent" ? "previous hop" : "original"} />
      </section>

      {!submitted && (
        <section id="sec-change">
          <h3>Change status</h3>
          <ChangeSection hop={hop} />
          <CorrectionNote items={hop.corrections} />
        </section>
      )}

      {!submitted && (
        <section id="sec-claims">
          <h3>Claims <span className="muted num">{hop.claims ? `${hop.claims.length} · ` : ""}{ref === "parent" ? "vs previous" : "vs original"}</span></h3>
          <ClaimsSection claims={hop.claims} against={ref} />
        </section>
      )}

      {!submitted && (
        <section id="sec-v7">
          <h3>ClaimDriftNet V7</h3>
          <V7Section v7={hop.v7} split={hop.split} flags={hop.labels} />
        </section>
      )}

      <section>
        <h3>Baseline scores <span className="muted num">{ref === "parent" ? "vs previous" : "vs original"}</span></h3>
        <BaselineScores scores={hop.baselines} models={baselineModels} against={ref}
          flags={submitted ? undefined : hop.labels} run={run} />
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

      {!submitted && (
        <details className="more">
          <summary>Prompt</summary>
          {hop.prompt_template
            ? <pre className="prompt">{hop.prompt_template.replace("{parent_text}", "[previous hop]")}</pre>
            : <p className="note">Retold by a team member from the original.</p>}
        </details>
      )}
    </>);
}
