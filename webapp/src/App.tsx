import { useEffect, useState } from "react";
import { api, type Meta, type SeedDetail, type SeedRow } from "./api";
import SeedList from "./components/SeedList";
import ChainGraph from "./components/ChainGraph";
import Inspector from "./components/Inspector";
import StatsView from "./components/StatsView";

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

  const r = meta?.report;
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">Rumor Tracer<small>Team 18, 50.040 NLP</small></div>
        <nav className="tabs" aria-label="Views">
          <button aria-current={route.view === "chains" ? "page" : undefined} onClick={() => go("chains", seedId)}>Chains</button>
          <button aria-current={route.view === "drift" ? "page" : undefined} onClick={() => go("drift")}>Drift by hop</button>
        </nav>
        {r?.hops !== undefined && (
          <div className="status">{r.hops} messages from {r.seeds_with_hops} passages, imported {r.imported_at?.slice(0, 10)}</div>
        )}
      </header>

      {error && <p className="error">{error}</p>}

      {!error && route.view === "drift" && <div className="main"><StatsView meta={meta} /></div>}

      {!error && route.view === "chains" && (
        <div className={`workspace${route.hop ? " with-inspector" : ""}`}>
          <SeedList seeds={seeds} current={seedId} onPick={(s) => go("chains", s)} />
          <main className="main">
            {!seeds.length && <p className="empty">No chains yet. Run <code>python -m rumor_tracer import-sheet</code> on a sheet export.</p>}
            {detail && (
              <>
                <div className="source">
                  <h1>{detail.source.title}</h1>
                  <div className="byline">
                    {detail.source.publisher}, {detail.source.published_date}. Collected by {detail.source.assigned_to}.{" "}
                    <a href={detail.source.source_url} target="_blank" rel="noreferrer">Open the source</a>
                  </div>
                  <details>
                    <summary>Read the original passage ({detail.source.root_words} words)</summary>
                    <p className="passage">{detail.source.root_text}</p>
                  </details>
                </div>
                <ChainGraph key={detail.source.seed_id} detail={detail} selected={route.hop}
                  onSelect={(h) => go("chains", seedId, h)} />
                <p className="hint">Each box is one retelling. Chain A starts with a person, Chain B with an AI; every
                  later hop only sees the message before it. Click a box to see what changed.</p>
              </>
            )}
          </main>
          {route.hop && <Inspector rowId={route.hop} meta={meta} onClose={() => go("chains", seedId)} />}
        </div>
      )}
    </div>
  );
}
