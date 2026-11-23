import { useMemo, useState } from "react";
import type { SeedRow } from "../api";
import { pct, ramp } from "../colour";

export default function SeedList({ seeds, current, onPick }: {
  seeds: SeedRow[];
  current: string | null;
  onPick: (seedId: string) => void;
}) {
  const [q, setQ] = useState("");
  const [member, setMember] = useState("");
  const members = useMemo(() => [...new Set(seeds.map((s) => s.assigned_to))].sort(), [seeds]);

  const shown = seeds.filter((s) =>
    (!member || s.assigned_to === member) &&
    (!q || `${s.title} ${s.publisher} ${s.root_text}`.toLowerCase().includes(q.toLowerCase())));

  return (
    <nav className="seedlist" aria-label="Source passages">
      <div className="filters">
        <input type="search" placeholder="Search titles and text" value={q} onChange={(e) => setQ(e.target.value)} />
        <select value={member} onChange={(e) => setMember(e.target.value)} aria-label="Collected by">
          <option value="">Everyone's passages</option>
          {members.map((m) => <option key={m} value={m}>Collected by {m}</option>)}
        </select>
      </div>
      <ul>
        {shown.map((s) => (
          <li key={s.seed_id}>
            <button aria-current={s.seed_id === current} onClick={() => onPick(s.seed_id)}>
              <div className="t">{s.title}</div>
              <div className="m">{s.publisher}, <span>{s.published_date}</span></div>
              <div className="drift-pair" title="Wording kept from the original after the last hop">
                {(["A", "B"] as const).map((k) => {
                  const c = s.chains[k];
                  const v = c ? c.final_root_similarity : null;
                  return [
                    <span key={`${k}l`}>{k}</span>,
                    <span key={`${k}b`} className="bar"><span style={{ width: pct(v), background: ramp(v === null ? null : Math.min(1, v / 0.7)) }} /></span>,
                    <span key={`${k}v`}>{c ? pct(v) : "–"}</span>,
                  ];
                })}
              </div>
            </button>
          </li>
        ))}
        {!shown.length && <li className="empty">No passages match.</li>}
      </ul>
    </nav>
  );
}
