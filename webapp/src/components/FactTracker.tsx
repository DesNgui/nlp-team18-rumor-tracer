import type { FactCompare } from "../api";

type Mark = { start: number; end: number; status: "kept" | "changed" | "new"; was?: string };

/** The hop's text with only its facts marked: kept, changed (and what it was), or new.
 *  Facts the hop lost are listed under it. Rewording is left unmarked on purpose. */
export default function FactTracker({ text, cmp, against }: {
  text: string; cmp: FactCompare; against: string;
}) {
  const marks: Mark[] = [
    ...cmp.facts.filter((f) => f.tgt).map((f) => ({
      start: f.tgt!.start, end: f.tgt!.end, status: f.status as "kept" | "changed",
      was: f.status === "changed" ? f.ref.text : undefined,
    })),
    ...cmp.new.map((n) => ({ start: n.tgt.start, end: n.tgt.end, status: "new" as const })),
  ].sort((a, b) => a.start - b.start);

  const parts: React.ReactNode[] = [];
  let at = 0;
  marks.forEach((m, i) => {
    if (m.start < at) return; // overlapping match: keep the first
    if (m.start > at) parts.push(text.slice(at, m.start));
    parts.push(
      <mark key={i} className={`fact ${m.status}`}
        title={m.status === "changed" ? `Was “${m.was}” in the ${against}` : m.status === "new" ? `Not in the ${against}` : `Kept from the ${against}`}>
        {text.slice(m.start, m.end)}
        {m.was && <span className="was">was {m.was}</span>}
      </mark>,
    );
    at = m.end;
  });
  parts.push(text.slice(at));

  const changed = cmp.facts.filter((f) => f.status === "changed");
  const dropped = cmp.facts.filter((f) => f.status === "dropped");
  const c = cmp.counts;

  return (
    <div className="facts">
      <div className="fact-counts" aria-label={`Facts compared with the ${against}`}>
        <span className="fc kept"><b className="num">{c.kept}</b> kept</span>
        <span className="fc changed"><b className="num">{c.changed}</b> changed</span>
        <span className="fc dropped"><b className="num">{c.dropped}</b> dropped</span>
        <span className="fc new"><b className="num">{c.new}</b> new</span>
      </div>

      <p className="fact-text">{parts}</p>

      {changed.length > 0 && (
        <div className="fact-list">
          <h4>Changed</h4>
          <ul>
            {changed.map((f, i) => (
              <li key={i}><span className="from">{f.ref.text}</span><svg className="arrow" viewBox="0 0 14 14" role="img" aria-label="became"><path d="M2 7h9M8 3.5 11.5 7 8 10.5" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>
                <span className="to">{f.tgt?.text}</span></li>
            ))}
          </ul>
        </div>
      )}
      {dropped.length > 0 && (
        <div className="fact-list">
          <h4>Dropped</h4>
          <div className="chips">{dropped.map((f, i) => <span key={i} className="chip dropped">{f.ref.text}</span>)}</div>
        </div>
      )}
    </div>
  );
}
