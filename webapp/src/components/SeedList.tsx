import { useEffect, useMemo, useRef, useState } from "react";
import type { SeedRow } from "../api";
import { pct, ramp } from "../colour";
import { SplitTag } from "./FinalSections";

/** Left drawer: every source passage, with wording kept after the last hop of each chain. */
export default function SeedList({ open, seeds, current, onPick, onClose }: {
  open: boolean;
  seeds: SeedRow[];
  current: string | null;
  onPick: (seedId: string) => void;
  onClose: () => void;
}) {
  const [q, setQ] = useState("");
  const [member, setMember] = useState("");
  const [split, setSplit] = useState("");
  const members = useMemo(() => [...new Set(seeds.map((s) => s.assigned_to))].sort(), [seeds]);
  const search = useRef<HTMLInputElement | null>(null);

  useEffect(() => { if (open) search.current?.focus(); }, [open]);

  const shown = seeds.filter((s) =>
    (!member || s.assigned_to === member) && (!split || s.split === split) &&
    (!q || `${s.title} ${s.publisher} ${s.root_text}`.toLowerCase().includes(q.toLowerCase())));

  return (
    <>
      <div className={`scrim${open ? " open" : ""}`} onClick={onClose} aria-hidden />
      <nav id="seed-drawer" className={`drawer drawer--left seedlist${open ? " open" : ""}`}
        aria-label="Source passages" {...({ inert: open ? undefined : "" } as Record<string, string | undefined>)}>
        <div className="drawer-head">
          <h2>Passages <span className="num muted">{shown.length}</span></h2>
          <button className="btn btn--secondary btn--icon" onClick={onClose} aria-label="Close passages">
            <svg viewBox="0 0 14 14" aria-hidden><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
          </button>
        </div>
        <div className="filters">
          <div className="field">
            <label htmlFor="seed-q">Search</label>
            <input id="seed-q" ref={search} type="search" value={q} onChange={(e) => setQ(e.target.value)} />
          </div>
          <div className="field">
            <label htmlFor="seed-member">Collected by</label>
            <select id="seed-member" value={member} onChange={(e) => setMember(e.target.value)}>
              <option value="">Everyone</option>
              {members.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="seed-split">Set</label>
            <select id="seed-split" value={split} onChange={(e) => setSplit(e.target.value)}>
              <option value="">All sets</option>
              <option value="train">Train</option>
              <option value="dev">Dev</option>
              <option value="test">Test</option>
            </select>
          </div>
        </div>
        <ul>
          {shown.map((s) => (
            <li key={s.seed_id}>
              <button aria-current={s.seed_id === current} onClick={() => onPick(s.seed_id)}>
                <div className="t">{s.split && <SplitTag split={s.split} />}{s.title}</div>
                <div className="drift-pair" aria-label="Wording kept after the last hop">
                  {(["A", "B"] as const).map((k) => {
                    const c = s.chains[k];
                    const v = c ? c.final_root_similarity : null;
                    return [
                      <span key={`${k}l`}>{k}</span>,
                      <span key={`${k}b`} className="bar" aria-hidden><span style={{ width: pct(v), background: ramp(v === null ? null : Math.min(1, v / 0.7)) }} /></span>,
                      <span key={`${k}v`} className="v num">{c ? pct(v) : "–"}</span>,
                    ];
                  })}
                </div>
              </button>
            </li>
          ))}
          {!shown.length && <li className="empty">No passages match.</li>}
        </ul>
      </nav>
    </>
  );
}
