import type { ChangeStatus, HopSummary } from "./api";

export type ColourBy = "root_similarity" | "number_retention" | "change" | "v7";

export const COLOUR_BY_LABEL: Record<ColourBy, string> = {
  root_similarity: "Wording kept from the original",
  number_retention: "Numbers kept from the original",
  change: "Change status (team flags)",
  v7: "ClaimDriftNet V7 review priority",
};

/* One-hue sequential ramp (dataviz reference blue, steps 250-650) for V7's warning rank: light = low, dark = high. */
const V7_STOPS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"];
export const V7_RAMP_CSS = `linear-gradient(90deg, ${V7_STOPS.join(", ")})`;
export function v7Colour(v: number | null | undefined): string {
  if (v == null) return "#d6d5d0";
  const x = Math.max(0, Math.min(1, v)) * (V7_STOPS.length - 1);
  return V7_STOPS[Math.round(x)];
}

/* Change status: what the team flags say happened at a hop (report, Section 3). */
export const STATUS: Record<ChangeStatus, { label: string; colour: string; tip: string }> = {
  // Validated with the dataviz palette checker (adjacent CVD ΔE ≥ 15, normal-vision ΔE ≥ 21).
  // Faithful is a deliberate neutral ("no change"), like the grey midpoint of a diverging scale.
  // Yellow sits below 3:1 on white, so every status always carries its text label.
  new: { label: "New here", colour: "#ec4647", tip: "Changed at this hop and still differs from the original" },
  inherited: { label: "Inherited", colour: "#f2a600", tip: "Differs from the original, carried over from an earlier hop" },
  corrected: { label: "Corrected", colour: "#008a17", tip: "This hop restored something earlier hops had changed" },
  faithful: { label: "Faithful", colour: "#c9c9c9", tip: "No change against the previous hop or the original" },
};
/* Chain series: categorical slots 1-2 (blue, orange), validated; both clear 3:1 on white. */
export const SERIES = { A: "#257de0", B: "#e76624" } as const;
export const STATUS_ORDER: ChangeStatus[] = ["new", "inherited", "corrected", "faithful"];
export const KIND_LABEL = { contradiction: "Contradiction", addition: "Addition", omission: "Omission" } as const;

const STOPS: [number, [number, number, number]][] = [
  [0, [181, 68, 46]], // drifted
  [0.5, [201, 162, 39]], // midway
  [1, [31, 111, 139]], // faithful
];

/** v in [0,1], 1 = faithful to the original. */
export function ramp(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "#d6d5d0";
  const x = Math.max(0, Math.min(1, v));
  for (let i = 1; i < STOPS.length; i++) {
    const [p1, c1] = STOPS[i];
    const [p0, c0] = STOPS[i - 1];
    if (x <= p1) {
      const t = (x - p0) / (p1 - p0);
      const c = c0.map((a, j) => Math.round(a + (c1[j] - a) * t));
      return `rgb(${c.join(",")})`;
    }
  }
  return "rgb(31,111,139)";
}

/** The colour a hop node takes under the chosen measure. */
export function hopColour(h: HopSummary, by: ColourBy): string {
  if (by === "change") return h.change?.overall ? STATUS[h.change.overall].colour : "#d6d5d0";
  if (by === "v7") return v7Colour(h.v7_max);
  // Similarity scores rarely reach 1 even for faithful retellings; stretch 0..0.7 onto the ramp.
  if (by === "root_similarity") return ramp(Math.min(1, h.root_similarity / 0.7));
  return ramp(h.number_retention);
}

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
