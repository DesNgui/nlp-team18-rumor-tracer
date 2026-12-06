import { useEffect, useRef, useState } from "react";
import { api, type AnalyzeResult } from "../api";
import ChainGraph from "./ChainGraph";
import FactMatrix from "./FactMatrix";
import Inspector from "./Inspector";

type Hop = { text: string; label: string };
type Draft = { root: string; hops: Hop[] };

const MAX_HOPS = 10;
const KEY = "try-draft";
const EMPTY: Draft = { root: "", hops: [{ text: "", label: "" }, { text: "", label: "" }] };
/* The worked example from the project report (Table 1). */
const EXAMPLE: Draft = {
  root: "In a study of 120 participants, 60% reported reduced headache symptoms after four weeks.",
  hops: [
    { text: "A study found a treatment helped 60% of people with headaches.", label: "" },
    { text: "Scientists discovered a treatment that works for most headache patients.", label: "" },
    { text: "Scientists have found a cure for headaches.", label: "" },
  ],
};

function readDraft(): Draft {
  try {
    const d = JSON.parse(sessionStorage.getItem(KEY) || "null");
    if (d && typeof d.root === "string" && Array.isArray(d.hops) && d.hops.length) return d;
  } catch { /* no storage */ }
  return EMPTY;
}

/** Two panes side by side from this width; below it, form and result take turns. */
const WIDE = "(min-width: 1000px)";
function useWide() {
  const [wide, setWide] = useState(() => window.matchMedia(WIDE).matches);
  useEffect(() => {
    const m = window.matchMedia(WIDE);
    const on = () => setWide(m.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return wide;
}

const Icon = {
  plus: <svg viewBox="0 0 14 14" aria-hidden><path d="M7 2.5v9M2.5 7h9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>,
  remove: <svg viewBox="0 0 14 14" aria-hidden><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>,
  back: <svg viewBox="0 0 14 14" aria-hidden><path d="M8.5 3 4.5 7l4 4" stroke="currentColor" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>,
};

const words = (s: string) => (s.trim() ? s.trim().split(/\s+/).length : 0);

/** Submit your own text: an original message and its retellings, analysed like the team chains. */
export default function TryView() {
  const [draft, setDraft] = useState<Draft>(readDraft);
  const [result, setResult] = useState<AnalyzeResult | null>(null);
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(true);
  const rootRef = useRef<HTMLTextAreaElement | null>(null);
  const wide = useWide();

  useEffect(() => { try { sessionStorage.setItem(KEY, JSON.stringify(draft)); } catch { /* no storage */ } }, [draft]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && selected) setSelected(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected]);

  const edit = (d: Draft) => { setDraft(d); if (result) setStale(true); };
  const setHop = (i: number, patch: Partial<Hop>) =>
    edit({ ...draft, hops: draft.hops.map((h, j) => (j === i ? { ...h, ...patch } : h)) });
  const addHop = () => edit({ ...draft, hops: [...draft.hops, { text: "", label: "" }] });
  const removeHop = (i: number) => edit({ ...draft, hops: draft.hops.filter((_, j) => j !== i) });
  const loadExample = () => { edit(EXAMPLE); setError(null); };

  const submit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    setError(null);
    if (!draft.root.trim()) { setError("Write the original message first."); rootRef.current?.focus(); return; }
    const empty = draft.hops.findIndex((h) => !h.text.trim());
    if (empty >= 0) {
      setError(`Retelling ${empty + 1} is empty. Write it or remove it.`);
      document.getElementById(`hop-${empty}`)?.focus();
      return;
    }
    setBusy(true);
    try {
      const r = await api.analyze(draft.root, draft.hops.map((h) => h.text), draft.hops.map((h) => h.label));
      setResult(r); setSelected(null); setStale(false); setShowForm(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "The analysis failed. Try again.");
    } finally {
      setBusy(false);
    }
  };

  const full = draft.hops.length >= MAX_HOPS;
  const formVisible = wide || !result || showForm;
  const resultVisible = wide || (!!result && !showForm);

  const form = (
    <form className="try-form" onSubmit={submit} noValidate aria-label="Your chain">
      <div className="try-scroll">
        <div className="try-head">
          <h1>Try your own chain</h1>
          <p className="lede">Paste an original message and how it was retold, hop by hop. Nothing you submit is stored.</p>
        </div>

        <div className="field">
          <div className="field-top">
            <label htmlFor="try-root">Original message</label>
            <span className="count num">{words(draft.root)} words</span>
          </div>
          <textarea id="try-root" ref={rootRef} rows={4} value={draft.root}
            onChange={(e) => edit({ ...draft, root: e.target.value })} />
        </div>

        <ol className="hop-list">
          {draft.hops.map((h, i) => (
            <li key={i} className="hop-item">
              <div className="field-top">
                <label htmlFor={`hop-${i}`}>Retelling {i + 1}</label>
                <span className="count num">{words(h.text)} words</span>
                <button type="button" className="btn btn--secondary btn--icon btn--quiet" onClick={() => removeHop(i)}
                  disabled={draft.hops.length === 1} aria-label={`Remove retelling ${i + 1}`}>{Icon.remove}</button>
              </div>
              <textarea id={`hop-${i}`} rows={3} value={h.text} onChange={(e) => setHop(i, { text: e.target.value })} />
              <div className="field field--inline">
                <label htmlFor={`hop-label-${i}`}>Written by</label>
                <input id={`hop-label-${i}`} type="text" value={h.label} maxLength={60}
                  onChange={(e) => setHop(i, { label: e.target.value })} />
              </div>
            </li>
          ))}
        </ol>
        <button type="button" className="btn btn--secondary add-hop" onClick={addHop} disabled={full}>
          {Icon.plus}{full ? `Up to ${MAX_HOPS} retellings` : "Add retelling"}
        </button>
      </div>

      <div className="try-actions">
        {error && <p className="form-error" role="alert">{error}</p>}
        <div className="try-buttons">
          <button type="button" className="btn btn--secondary" onClick={loadExample}>Use the example</button>
          <button type="submit" className="btn btn--primary" disabled={busy}>
            {busy ? "Analysing…" : result && !stale ? "Analyse again" : "Analyse chain"}
          </button>
        </div>
        <p className="note" aria-live="polite">{busy ? "Scoring with the baseline models. The first run takes a few seconds longer." : ""}</p>
      </div>
    </form>
  );

  const n = result?.chains.U?.length ?? 0;
  const models = result?.baseline_models.map((m) => m.name).join(", ");

  return (
    <main className={`try-layout${wide ? " wide" : ""}`} id="top">
      {formVisible && form}

      {resultVisible && (
        <section className="try-result" aria-label="Analysis">
          {result ? (
            <div className="stage">
              <ChainGraph detail={result} selected={selected} onSelect={setSelected}
                colourOptions={["root_similarity", "number_retention"]}
                footer={<FactMatrix matrix={result.facts} selected={selected} onSelect={setSelected} />}
                lead={
                  <div className="passage-head">
                    {!wide && (
                      <button className="btn btn--secondary" onClick={() => setShowForm(true)}>{Icon.back}Edit chain</button>
                    )}
                    <div className="passage-title">
                      <h1>Your chain</h1>
                      <span className="byline"><span className="num">{n} {n === 1 ? "retelling" : "retellings"}</span>
                        {models ? ` · scored by ${models}` : " · baseline models not available"}</span>
                    </div>
                    {stale && <span className="stale-tag" role="status">Edited since this analysis</span>}
                  </div>
                } />
              {selected && (
                <Inspector rowId={selected} detail={result} onClose={() => setSelected(null)}
                  provided={selected === "root" ? undefined : result.hops[selected]}
                  baselineModels={result.baseline_models} />
              )}
            </div>
          ) : (
            <div className="try-empty">
              <h2>Your analysis appears here</h2>
              <ol className="try-steps">
                <li><b>Chain graph.</b> Each retelling as a box, coloured by how much wording and how many numbers it keeps.</li>
                <li><b>Fact matrix.</b> Every number, date and name in the original, followed hop by hop: kept, changed or dropped.</li>
                <li><b>Hop details.</b> Select a box to see its facts marked in the text and the baseline scores for
                  contradiction, addition and omission.</li>
              </ol>
              <button type="button" className="btn btn--secondary" onClick={() => { loadExample(); }}>Use the example</button>
            </div>
          )}
        </section>
      )}
    </main>
  );
}
