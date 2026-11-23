import { useEffect, useState } from "react";
import { api, type FactKind, type FactMatrix as Matrix } from "../api";

const KIND: Record<FactKind, string> = { number: "Number", time: "Date", name: "Name" };
const STATUS = { kept: "kept", changed: "changed to", dropped: "dropped" } as const;

function readOpen() {
  try { return localStorage.getItem("facts-open") === "1"; } catch { return false; }
}

/** Bottom strip under the graph: each fact of the original (rows) through every hop (columns). */
export default function FactMatrix({ seedId, selected, onSelect }: {
  seedId: string; selected: string | null; onSelect: (rowId: string) => void;
}) {
  const [m, setM] = useState<Matrix | null>(null);
  const [open, setOpen] = useState(readOpen);

  useEffect(() => { setM(null); api.facts(seedId).then(setM).catch(() => setM(null)); }, [seedId]);
  useEffect(() => { try { localStorage.setItem("facts-open", open ? "1" : "0"); } catch { /* private mode */ } }, [open]);

  const lanes = (["A", "B"] as const).filter((l) => m?.chains[l]?.length);
  const kept = (l: "A" | "B") => {
    const cols = m?.chains[l];
    if (!cols?.length) return null;
    return cols[cols.length - 1].cells.filter((c) => c.status === "kept").length;
  };

  return (
    <section className={`matrix${open ? " open" : ""}`} aria-label="Fact matrix">
      <button className="matrix-head" onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="matrix-body">
        <span className="matrix-title">Facts</span>
        {m && (
          <span className="matrix-sum">
            <span className="num">{m.rows.length}</span> in the original
            {lanes.map((l) => (
              <span key={l}> · Chain {l} keeps <span className="num">{kept(l)}</span> by hop {m.chains[l]!.length}</span>
            ))}
          </span>
        )}
        <svg className="chev" viewBox="0 0 14 14" aria-hidden><path d="M3.5 9l3.5-3.5L10.5 9" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" /></svg>
      </button>

      {open && m && (
        <div className="matrix-body" id="matrix-body">
          <table>
            <thead>
              <tr>
                <th className="fact-col" scope="col"><span className="sr-only">Fact</span></th>
                {lanes.map((l) => m.chains[l]!.map((col, i) => (
                  <th key={col.row_id} scope="col" className={`${i === 0 ? "lane-start " : ""}${col.row_id === selected ? "sel" : ""}`}>
                    <button onClick={() => onSelect(col.row_id)} aria-label={`Open chain ${l} hop ${col.hop}`}>{l}{col.hop}</button>
                  </th>
                )))}
              </tr>
            </thead>
            <tbody>
              {m.rows.map((r, ri) => (
                <tr key={ri}>
                  <th scope="row" className="fact-col">
                    <span className="kind">{KIND[r.kind]}</span><span className="ft" title={r.text}>{r.text}</span>
                  </th>
                  {lanes.map((l) => m.chains[l]!.map((col, i) => {
                    const c = col.cells[ri];
                    const tip = `${l}${col.hop}: ${STATUS[c.status]}${c.status === "changed" ? ` “${c.text}”` : ""}`;
                    return (
                      <td key={col.row_id} className={`${i === 0 ? "lane-start " : ""}${col.row_id === selected ? "sel" : ""}`}>
                        <button className={`cell ${c.status}`} title={tip} aria-label={tip} onClick={() => onSelect(col.row_id)} />
                      </td>
                    );
                  }))}
                </tr>
              ))}
              <tr className="new-row">
                <th scope="row" className="fact-col"><span className="kind">New</span><span className="ft">Facts not in the original</span></th>
                {lanes.map((l) => m.chains[l]!.map((col, i) => (
                  <td key={col.row_id} className={`${i === 0 ? "lane-start " : ""}${col.row_id === selected ? "sel" : ""}`}
                    title={col.new.join(", ") || "None"}>
                    {col.new.length ? <span className="num new-count">+{col.new.length}</span> : <span className="muted">–</span>}
                  </td>
                )))}
              </tr>
            </tbody>
          </table>
          <div className="matrix-key" aria-hidden>
            <span><i className="cell kept" />Kept</span><span><i className="cell changed" />Changed</span>
            <span><i className="cell dropped" />Dropped</span>
          </div>
        </div>
      )}
    </section>
  );
}
