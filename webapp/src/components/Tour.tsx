import { useEffect, useState } from "react";

/* A guided example for demos: one chain told end to end, then the test-set results. Every step opens a real view
   and scrolls to the part it describes; the text states what that view shows for these hops. */

type Step = { hash: string; target?: string; title: string; body: string };

const STEPS: Step[] = [
  {
    hash: "#/chains/seed_001/A_001_h1", target: "sec-facts",
    title: "A fact changes at the first retelling",
    body: "A team member retold a Ministry of Manpower report. The fact tracker marks “1Q 2026” retold as “second quarter in 2026”, and three employment figures (2,200, 5,400 and 9,200) dropped.",
  },
  {
    hash: "#/chains/seed_001/A_001_h1", target: "sec-change",
    title: "The annotation review caught it too",
    body: "Ko Ko's review corrected four flags on this hop: contradiction and omission are now Yes against both the previous message and the original, with the quoted evidence.",
  },
  {
    hash: "#/chains/seed_001/A_001_h1", target: "sec-claims",
    title: "Claim by claim",
    body: "Qwen split the retelling into claims. “9400 in second quarter in 2026” is matched to the original's “9,400 in 1Q 2026” claim, and the check notes that the numbers differ. A match is closeness, not a verdict.",
  },
  {
    hash: "#/chains/seed_004/B_004_h4", target: "sec-v7",
    title: "ClaimDriftNet V7 on a test message",
    body: "This AI-only hop is in the test set. V7 ranks it 4th of 150 test messages for review, and the team flagged a contradiction against both references.",
  },
  {
    hash: "#/results",
    title: "Across the whole test set",
    body: "V7 has the best test F1 (0.3965). Reviewing the 30 messages it ranks highest finds 24 of the 64 drifted ones; V6 finds 20, random order about 13.",
  },
];

/** Scroll the drawer section into view once it has rendered (the hop loads asynchronously). */
function reveal(id?: string) {
  if (!id) return;
  let tries = 0;
  const t = window.setInterval(() => {
    const el = document.getElementById(id);
    if (el || ++tries > 30) {
      window.clearInterval(t);
      if (!el) return;
      el.scrollIntoView({ block: "start", behavior: "smooth" });
      document.querySelectorAll(".tour-focus").forEach((x) => x.classList.remove("tour-focus"));
      el.classList.add("tour-focus");
    }
  }, 100);
}

export default function Tour({ onClose }: { onClose: () => void }) {
  const [i, setI] = useState(0);
  const s = STEPS[i];

  useEffect(() => {
    if (window.location.hash !== s.hash) window.location.hash = s.hash;
    reveal(s.target);
  }, [i]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => document.querySelectorAll(".tour-focus").forEach((x) => x.classList.remove("tour-focus")), []);

  return (
    <div className="tour" role="dialog" aria-label="Example walkthrough" aria-live="polite">
      <div className="tour-head">
        <span className="tour-count num">{i + 1} of {STEPS.length}</span>
        <button className="btn btn--secondary btn--icon btn--quiet" onClick={onClose} aria-label="Close the walkthrough">
          <svg viewBox="0 0 14 14" aria-hidden><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
        </button>
      </div>
      <h2>{s.title}</h2>
      <p>{s.body}</p>
      <div className="tour-actions">
        <button className="btn btn--secondary" onClick={() => setI(i - 1)} disabled={i === 0}>Back</button>
        {i < STEPS.length - 1
          ? <button className="btn btn--primary" onClick={() => setI(i + 1)}>Next</button>
          : <button className="btn btn--primary" onClick={onClose}>Finish</button>}
      </div>
    </div>
  );
}
