import { useEffect, useMemo, useState } from "react";
import { api, type ChangeStatus, type FactMatrix as Matrix, type KeyClaims, type Meta, type SeedDetail, type SeedRow } from "./api";
import SeedList from "./components/SeedList";
import ChainGraph from "./components/ChainGraph";
import Inspector from "./components/Inspector";
import StatsView from "./components/StatsView";
import FactMatrix from "./components/FactMatrix";
import TryView from "./components/TryView";
import ResultsView from "./components/ResultsView";
import Tour from "./components/Tour";
import { SplitTag } from "./components/FinalSections";

type View = "chains" | "drift" | "results" | "try";

/** URL hash holds the view: #/chains/<seed_id>/<row_id?>, #/drift, #/results or #/try */
function readHash() {
  const [, v, seed, hop] = window.location.hash.split("/");
  const view: View = v === "drift" || v === "results" || v === "try" ? v : "chains";
  return { view, seed: seed || null, hop: hop || null };
}

export default function App() {
  const [route, setRoute] = useState(readHash());
  const [meta, setMeta] = useState<Meta | null>(null);
  const [seeds, setSeeds] = useState<SeedRow[]>([]);
  const [detail, setDetail] = useState<SeedDetail | null>(null);
  const [matrix, setMatrix] = useState<Matrix | null>(null);
  const [keyClaims, setKeyClaims] = useState<KeyClaims | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [listOpen, setListOpen] = useState(false);
  const [tour, setTour] = useState(false);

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
    setDetail(null); setMatrix(null); setKeyClaims(null);
    api.seed(seedId).then(setDetail).catch((e) => setError(String(e.message ?? e)));
    api.facts(seedId).then(setMatrix).catch(() => setMatrix(null));
    api.keyClaims(seedId).then(setKeyClaims).catch(() => setKeyClaims(null));
  }, [seedId]);

  const go = (view: View, seed?: string | null, hop?: string | null) => {
    window.location.hash = ["", view, seed ?? "", hop ?? ""].join("/").replace(/\/+$/, "");
  };

  // Esc closes the open drawer, hop details first (the Try view handles its own)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || route.view !== "chains") return;
      if (route.hop) go("chains", seedId);
      else if (listOpen) setListOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const status = useMemo(() => {
    const out: Record<string, ChangeStatus | null> = {};
    Object.values(detail?.chains ?? {}).forEach((hs) => hs?.forEach((h) => { out[h.row_id] = h.change?.overall ?? null; }));
    return out;
  }, [detail]);

  const s = detail?.source;
  const views: [View, string][] = [["chains", "Chains"], ["drift", "Drift by hop"], ["results", "Results"], ["try", "Try your own"]];
  return (
    <div className="shell">
      <header className="topbar">
        <a className="skip-link" href="#top">Skip to content</a>
        <div className="brand">
          <span className="mark" aria-hidden>R</span>
          <span className="name">Rumor Tracer</span>
        </div>
        <nav className="views" aria-label="Views">
          {views.map(([v, label]) => (
            <button key={v} aria-current={route.view === v ? "page" : undefined}
              onClick={() => go(v, v === "chains" ? seedId : null)}>{label}</button>
          ))}
        </nav>
        <button className="btn btn--secondary tour-btn" onClick={() => setTour(true)} disabled={tour}>
          <svg viewBox="0 0 14 14" aria-hidden><path d="M3 1.8v10.4L12 7z" fill="currentColor" /></svg>
          Example walkthrough
        </button>
      </header>

      {error && <p className="error" role="alert">{error}</p>}

      {!error && route.view === "drift" && <main className="main" id="top"><StatsView meta={meta} /></main>}

      {!error && route.view === "results" && <main className="main" id="top"><ResultsView /></main>}

      {!error && route.view === "try" && <TryView />}

      {!error && route.view === "chains" && (
        <main className="stage" id="top">
          {!seeds.length && meta && <p className="empty">No chains yet. Run <code>python -m rumor_tracer import-sheet</code> with the team Sheet export.</p>}
          {detail && s && (
            <ChainGraph key={s.seed_id} detail={detail} selected={route.hop}
              onSelect={(h) => go("chains", seedId, h)}
              footer={<FactMatrix matrix={matrix} status={status} keyClaims={keyClaims} selected={route.hop} onSelect={(h) => go("chains", seedId, h)} />}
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
                      <SplitTag split={s.split} />{s.split && " "}
                      {s.publisher}, <span className="num">{s.published_date}</span>
                      {/* 11 source cells hold a title instead of a URL (a known data issue): link only real URLs */}
                      {/^https?:\/\//.test(s.source_url) && <>{" · "}<a href={s.source_url} target="_blank" rel="noreferrer">Source</a></>}
                    </span>
                  </div>
                </div>
              } />
          )}
          {route.hop && detail && (
            <Inspector rowId={route.hop} detail={detail} onClose={() => go("chains", seedId)}
              baselineModels={meta?.baselines?.models ?? []} run={meta?.baselines?.run} />
          )}
        </main>
      )}

      {route.view === "chains" && (
        <SeedList open={listOpen} seeds={seeds} current={seedId}
          onClose={() => setListOpen(false)}
          onPick={(id) => { setListOpen(false); go("chains", id); }} />
      )}

      {tour && <Tour onClose={() => setTour(false)} />}
    </div>
  );
}
