import { useEffect, useState } from "react";
import { api, type Meta, type SeedDetail, type SeedRow } from "./api";
import SeedList from "./components/SeedList";
import ChainGraph from "./components/ChainGraph";
import Inspector from "./components/Inspector";
import StatsView from "./components/StatsView";
import FactMatrix from "./components/FactMatrix";

/** URL hash holds the view: #/chains/<seed_id>/<row_id?>  or  #/drift */
function readHash() {
  const [, view, seed, hop] = window.location.hash.split("/");
  return { view: view === "drift" ? "drift" : "chains", seed: seed || null, hop: hop || null } as const;
}

export default function App() {
  const [route, setRoute] = useState(readHash());
  const [meta, setMeta] = useState<Meta | null>(null);
  const [seeds, setSeeds] = useState<SeedRow[]>([]);
  const [detail, setDetail] = useState<SeedDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [listOpen, setListOpen] = useState(false);

  useEffect(() => {
    const on = () => setRoute(readHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  useEffect(() => {
    Promise.all([api.meta(), api.seeds()])
      .then(([m, s]) => { setMeta(m); setSeeds(s); })
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  const seedId = route.seed ?? seeds[0]?.seed_id ?? null;
  useEffect(() => {
    if (!seedId) return;
    setDetail(null);
    api.seed(seedId).then(setDetail).catch((e) => setError(String(e.message ?? e)));
  }, [seedId]);

  const go = (view: string, seed?: string | null, hop?: string | null) => {
    window.location.hash = ["", view, seed ?? "", hop ?? ""].join("/").replace(/\/+$/, "");
  };

  // Esc closes the open drawer, hop details first
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (route.hop) go("chains", seedId);
      else if (listOpen) setListOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const s = detail?.source;
  return (
    <div className="shell">
      <header className="topbar">
        <a className="skip-link" href="#top">Skip to content</a>
        <div className="brand">
          <span className="mark" aria-hidden>R</span>
          <span className="name">Rumor Tracer</span>
        </div>
        <nav className="views" aria-label="Views">
          <button aria-current={route.view === "chains" ? "page" : undefined} onClick={() => go("chains", seedId)}>Chains</button>
          <button aria-current={route.view === "drift" ? "page" : undefined} onClick={() => go("drift")}>Drift by hop</button>
        </nav>
      </header>

      {error && <p className="error" role="alert">{error}</p>}

      {!error && route.view === "drift" && <main className="main" id="top"><StatsView meta={meta} /></main>}

      {!error && route.view === "chains" && (
        <main className="stage" id="top">
          {!seeds.length && <p className="empty">No chains yet. Run <code>python -m rumor_tracer import-sheet</code>.</p>}
          {detail && s && (
            <ChainGraph key={s.seed_id} detail={detail} selected={route.hop}
              onSelect={(h) => go("chains", seedId, h)}
              footer={<FactMatrix seedId={s.seed_id} selected={route.hop} onSelect={(h) => go("chains", seedId, h)} />}
              lead={
                <div className="passage-head">
                  <button className="btn btn--secondary" onClick={() => setListOpen(true)} aria-expanded={listOpen}
                    aria-controls="seed-drawer">
                    <svg viewBox="0 0 14 14" aria-hidden><path d="M2 3.5h10M2 7h10M2 10.5h10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
                    Passages
                  </button>
                  <div className="passage-title">
                    <h1 title={s.title}>{s.title}</h1>
                    <span className="byline">
                      {s.publisher}, <span className="num">{s.published_date}</span>{" · "}
                      <a href={s.source_url} target="_blank" rel="noreferrer">Source</a>
                    </span>
                  </div>
                </div>
              } />
          )}
          {route.hop && detail && (
            <Inspector rowId={route.hop} detail={detail} meta={meta} onClose={() => go("chains", seedId)} />
          )}
        </main>
      )}

      {route.view === "chains" && (
        <SeedList open={listOpen} seeds={seeds} current={seedId}
          onClose={() => setListOpen(false)}
          onPick={(id) => { setListOpen(false); go("chains", id); }} />
      )}
    </div>
  );
}
