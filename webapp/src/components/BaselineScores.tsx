import { useState } from "react";
import type { BaselineContext, BaselineModel, ChangeKind, Flags, HopBaselines } from "../api";
import { KIND_LABEL } from "../colour";

const KINDS: ChangeKind[] = ["contradiction", "addition", "omission"];
const CONTEXT_LABEL: Record<BaselineContext, string> = { both: "Both", parent: "Previous only", root: "Original only" };

/** Each baseline's message score for one reference, against its decision threshold, with the team flag below. */
export default function BaselineScores({ scores, models, against, flags, run }: {
  scores: HopBaselines | null;
  models: BaselineModel[];
  against: "parent" | "root";
  flags?: Flags;
  run?: string | null;
}) {
  const [ctx, setCtx] = useState<BaselineContext>("both");
  if (!models.length) {
    return <p className="note">No baseline run yet. Run <code>python -m rumor_tracer score --run &lt;name&gt;</code> to add scores here.</p>;
  }
  if (!scores) return <p className="note">This hop is not in the baseline run{run ? ` (${run})` : ""}.</p>;
  const hasFlags = !!flags && KINDS.some((k) => flags[`${against}_${k}`] != null);

  return (
    <div className="baselines">
      <div className="seg seg--sm" role="group" aria-label="References the models were given">
        {(Object.keys(CONTEXT_LABEL) as BaselineContext[]).map((c) => (
          <button key={c} aria-pressed={ctx === c} onClick={() => setCtx(c)}>{CONTEXT_LABEL[c]}</button>
        ))}
      </div>
      <table className="scores">
        <thead>
          <tr>
            <th scope="col"><span className="sr-only">Model</span></th>
            {KINDS.map((k) => <th key={k} scope="col">{KIND_LABEL[k]}</th>)}
          </tr>
        </thead>
        <tbody>
          {models.map((m) => {
            const r = scores[m.model]?.[ctx];
            return (
              <tr key={m.model}>
                <th scope="row">{m.name}</th>
                {KINDS.map((k) => {
                  const key = `${against}_${k}`;
                  const s = r?.scores[key];
                  if (s == null) return <td key={k} className="na" title="This model does not score this">–</td>;
                  const t = r!.thresholds[key] ?? 0.5;
                  const on = s >= t;
                  return (
                    <td key={k} className={on ? "on" : ""} title={`Score ${s.toFixed(2)}, flags at ${t.toFixed(2)} or more`}>
                      <span className="score-bar" aria-hidden><span style={{ width: `${Math.round(s * 100)}%` }} /><i style={{ left: `${Math.round(t * 100)}%` }} /></span>
                      <span className="num">{s.toFixed(2)}</span>
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {hasFlags && (
            <tr className="team-row">
              <th scope="row">Team flag</th>
              {KINDS.map((k) => {
                const v = flags![`${against}_${k}`];
                return <td key={k} className={v === 1 ? "yes" : "no"}>{v === 1 ? "Yes" : v === 0 ? "No" : "–"}</td>;
              })}
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
