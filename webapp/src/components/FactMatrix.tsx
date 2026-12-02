import { useEffect, useState } from "react";
import type { ChangeStatus, FactKind, FactMatrix as Matrix, Lane } from "../api";
import { STATUS } from "../colour";

const KIND: Record<FactKind, string> = { number: "Number", time: "Date", name: "Name" };
const STATUS_WORD = { kept: "kept", changed: "changed to", dropped: "dropped" } as const;

function readOpen() {
  try { return localStorage.getItem("facts-open") === "1"; } catch { return false; }
}

/** Bottom strip under the graph: each fact of the original (rows) through every hop (columns). */
export default function FactMatrix({ matrix: m, selected, onSelect, status }: {
  matrix: Matrix | null;
  selected: string | null;
  onSelect: (rowId: string) => void;
  /** Change status per hop (row_id), from the team flags; omitted for submitted chains. */
  status?: Record<string, ChangeStatus | null>;
}) {
  const [open, setOpen] = useState(readOpen);
  useEffect(() => { try { localStorage.setItem("facts-open", open ? "1" : "0"); } catch { /* private mode */ } }, [open]);

  const lanes = (["A", "B", "U"] as Lane[]).filter((l) => m?.chains[l]?.length);
  const short = (l: Lane) => (l === "U" ? "" : l);
  const kept = (l: Lane) => {
    const cols = m?.chains[l];
    if (!cols?.length) return null;
    return cols[cols.length - 1].cells.filter((c) => c.status === "kept").length;
  };
  const hasStatus = !!status && lanes.some((l) => m!.chains[l]!.some((c) => status[c.row_id]));
  const cls = (i: number, rowId: string) => `${i === 0 ? "lane-start " : ""}${rowId === selected ? "sel" : ""}`;

  return (
    <section className={`matrix${open ? " open" : ""}`} aria-label="Fact matrix">
      <button className="matrix-head" onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="matrix-body">
        <span className="matrix-title">Facts</span>
        {m ? (
          <span className="matrix-sum">
            <span className="num">{m.rows.length}</span> in the original
            {lanes.map((l) => (
              <span key={l}> · {l === "U" ? "Kept" : `Chain ${l} keeps`} <span className="num">{kept(l)}</span> by hop {m.chains[l]!.length}</span>
            ))}
          </span>
        ) : <span className="matrix-sum skeleton-line" aria-label="Loading facts" />}
        <svg className="chev" viewBox="0 0 14 14" aria-hidden><path d="M3.5 9l3.5-3.5L10.5 9" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" /></svg>
      </button>

      {open && m && (
        <div className="matrix-body" id="matrix-body">
          {!m.rows.length ? (
            <p className="note matrix-empty">No numbers, dates or names found in the original, so there is nothing to follow.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th className="fact-col" scope="col"><span className="sr-only">Fact</span></th>
                  {lanes.map((l) => m.chains[l]!.map((col, i) => (
                    <th key={col.row_id} scope="col" className={cls(i, col.row_id)}>
                      <button onClick={() => onSelect(col.row_id)} aria-label={`Open hop ${col.hop}${l === "U" ? "" : ` of chain ${l}`}`}>{short(l)}{col.hop}</button>
                    </th>
                  )))}
                </tr>
              </thead>
              <tbody>
                {hasStatus && (
                  <tr className="status-row">
                    <th scope="row" className="fact-col"><span className="kind">Team</span><span className="ft">Change status</span></th>
                    {lanes.map((l) => m.chains[l]!.map((col, i) => {
                      const s = status![col.row_id];
                      return (
                        <td key={col.row_id} className={cls(i, col.row_id)} title={s ? `${short(l)}${col.hop}: ${STATUS[s].label}` : undefined}>
                          {s ? <i className="status-dot" style={{ background: STATUS[s].colour }} aria-label={STATUS[s].label} /> : <span className="muted">–</span>}
                        </td>
                      );
                    }))}
                  </tr>
                )}
                {m.rows.map((r, ri) => (
                  <tr key={ri}>
                    <th scope="row" className="fact-col">
                      <span className="kind">{KIND[r.kind]}</span><span className="ft" title={r.text}>{r.text}</span>
                    </th>
                    {lanes.map((l) => m.chains[l]!.map((col, i) => {
                      const c = col.cells[ri];
                      const tip = `${short(l)}${col.hop}: ${STATUS_WORD[c.status]}${c.status === "changed" ? ` “${c.text}”` : ""}`;
                      return (
                        <td key={col.row_id} className={cls(i, col.row_id)}>
                          <button className={`cell ${c.status}`} title={tip} aria-label={tip} onClick={() => onSelect(col.row_id)} />
                        </td>
                      );
                    }))}
                  </tr>
                ))}
                <tr className="new-row">
                  <th scope="row" className="fact-col"><span className="kind">New</span><span className="ft">Facts not in the original</span></th>
                  {lanes.map((l) => m.chains[l]!.map((col, i) => (
                    <td key={col.row_id} className={cls(i, col.row_id)} title={col.new.join(", ") || "None"}>
                      {col.new.length ? <span className="num new-count">+{col.new.length}</span> : <span className="muted">–</span>}
                    </td>
                  )))}
                </tr>
              </tbody>
            </table>
          )}
          <div className="matrix-key" aria-hidden>
            <span><i className="cell kept" />Kept</span><span><i className="cell changed" />Changed</span>
            <span><i className="cell dropped" />Dropped</span>
          </div>
        </div>
      )}
    </section>
  );
}
