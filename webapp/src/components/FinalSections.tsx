import { useState } from "react";
import type { Claim, Correction, Mismatch, SplitName, V7Scores } from "../api";

/* Ko Ko's fixed-split work in the hop drawer: corrected flags, Qwen claims with their closest matches, V7 warnings. */

const FIELD: Record<string, string> = {
  parent_contradiction: "Contradiction vs previous", parent_addition: "Addition vs previous", parent_omission: "Omission vs previous",
  root_contradiction: "Contradiction vs original", root_addition: "Addition vs original", root_omission: "Omission vs original",
};
const MISMATCH: Record<Mismatch, string> = { numbers: "Numbers differ", dates: "Dates differ", negation: "Negation differs", hedging: "Hedging differs" };
export const SPLIT_LABEL: Record<SplitName, string> = { train: "Train", dev: "Dev", test: "Test" };
const yn = (v: number) => (v ? "Yes" : "No");

export function SplitTag({ split }: { split?: SplitName | null }) {
  if (!split) return null;
  return <span className={`split-tag ${split}`} title={`In the ${split} set of the fixed passage split`}>{SPLIT_LABEL[split]}</span>;
}

/** The flags Ko Ko's annotation review changed on this hop, with the reason and the quoted evidence. */
export function CorrectionNote({ items }: { items?: Correction[] }) {
  if (!items?.length) return null;
  return (
    <div className="correction" role="note">
      <h4>Corrected in the annotation review</h4>
      <ul>
        {items.map((c, i) => (
          <li key={i}>
            <div className="corr-head"><b>{FIELD[c.field] ?? c.field}</b>
              <span className="corr-change num">{yn(c.old)} <span aria-label="changed to">→</span> {yn(c.new)}</span></div>
            <p>{c.reason}</p>
            <p className="corr-evidence"><span>Reference</span> “{c.reference_evidence}” <span>Retelling</span> “{c.child_evidence}”</p>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Qwen claims of the retelling, each with its closest claim in the chosen reference. Closeness is not a verdict. */
export function ClaimsSection({ claims, against }: { claims: Claim[] | null; against: "parent" | "root" }) {
  const [open, setOpen] = useState<string | null>(null);
  if (!claims) return <p className="note">No extracted claims for this message.</p>;
  if (!claims.length) return <p className="note">Qwen found no claims in this message.</p>;
  const refName = against === "parent" ? "previous message" : "original";
  return (
    <>
      <ol className="claims">
        {claims.map((c, i) => {
          const matches = against === "parent" ? c.parent_matches : c.root_matches;
          const mismatch = against === "parent" ? c.parent_mismatch : c.root_mismatch;
          const top = matches[0];
          const isOpen = open === c.claim_id;
          return (
            <li key={c.claim_id} className="claim">
              <div className="claim-text"><span className="claim-n num">{i + 1}</span>{c.text}</div>
              {top ? (
                <div className="claim-match">
                  <div className="match-head">
                    <span className="muted">Closest in the {refName}</span>
                    <span className="sim num" title="SBERT cosine similarity of the two claims">{Math.round(top.similarity * 100)}% similar</span>
                  </div>
                  <div className="match-text">{top.text}</div>
                  {mismatch.length > 0 && (
                    <div className="mismatch">{mismatch.map((m) => <span key={m} className="mm">{MISMATCH[m]}</span>)}</div>
                  )}
                  {matches.length > 1 && (
                    <button className="link-btn" onClick={() => setOpen(isOpen ? null : c.claim_id)} aria-expanded={isOpen}>
                      {isOpen ? "Hide other candidates" : `Show ${matches.length - 1} other candidates`}
                    </button>
                  )}
                  {isOpen && (
                    <ul className="others">
                      {matches.slice(1).map((m) => (
                        <li key={m.claim_id}><span className="sim num">{Math.round(m.similarity * 100)}%</span> {m.text}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ) : <div className="claim-match muted">No claim in the {refName} to compare.</div>}
            </li>
          );
        })}
      </ol>
      <p className="note">Claims extracted by Qwen3-4B; matches found by SBERT similarity. A close match is not proof that the
        fact survived, and the mismatch checks compare the closest match only.</p>
    </>
  );
}

const V7_FLAGS: [string, string][] = [
  ["parent_contradiction", "Contradiction vs previous"], ["parent_addition", "Addition vs previous"],
  ["root_contradiction", "Contradiction vs original"], ["root_addition", "Addition vs original"],
];

/** ClaimDriftNet V7 (seven-family average): warning ranks and the review queue, for dev and test messages. */
export function V7Section({ v7, split, flags }: { v7?: V7Scores | null; split?: SplitName | null; flags?: Record<string, 0 | 1 | null> }) {
  if (!v7) {
    return <p className="note">{split === "train"
      ? "This message is in the training set. V7 scores are published for dev and test messages only."
      : "No V7 scores for this message."}</p>;
  }
  return (
    <>
      <p className={`queue-line${v7.in_queue ? " hit" : ""}`}>
        {v7.in_queue
          ? <><b>In V7's review queue:</b> ranked <span className="num">{v7.queue_position} of {v7.queue_size}</span> {v7.split} messages (top <span className="num">{v7.queue_slots}</span> are reviewed).</>
          : <>Not in V7's review queue: ranked <span className="num">{v7.queue_position} of {v7.queue_size}</span> {v7.split} messages (top <span className="num">{v7.queue_slots}</span> are reviewed).</>}
      </p>
      <table className="scores v7">
        <thead><tr><th scope="col"><span className="sr-only">Warning</span></th><th scope="col">Warning rank</th><th scope="col">Team flag</th></tr></thead>
        <tbody>
          {V7_FLAGS.map(([k, label]) => {
            const s = v7.ranks[k];
            const f = flags?.[k];
            return (
              <tr key={k}>
                <th scope="row">{label}</th>
                <td><span className="score-bar" aria-hidden><span style={{ width: `${Math.round(s * 100)}%` }} /></span><span className="num">{s.toFixed(2)}</span></td>
                <td className={f === 1 ? "yes" : "no"}>{f === 1 ? "Yes" : f === 0 ? "No" : "–"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="note">A rank is where this message falls among development messages for that warning (1.00 = most
        suspicious). V7's yes/no cutoffs are not published, so the queue is the ranking the report evaluates.</p>
    </>
  );
}
