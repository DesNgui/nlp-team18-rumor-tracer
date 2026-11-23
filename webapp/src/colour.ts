import type { HopSummary } from "./api";

export type ColourBy = "root_similarity" | "number_retention" | "human_flags";

export const COLOUR_BY_LABEL: Record<ColourBy, string> = {
  root_similarity: "Wording kept from the original",
  number_retention: "Numbers kept from the original",
  human_flags: "Team flags against the original",
};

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

/** Similarity scores rarely reach 1 even for faithful retellings; stretch 0..0.7 onto the ramp. */
export function hopValue(h: HopSummary, by: ColourBy): number | null {
  if (by === "root_similarity") return Math.min(1, h.root_similarity / 0.7);
  if (by === "number_retention") return h.number_retention;
  if (h.root_change === null) return null;
  return h.root_change === 1 ? 0 : 1;
}

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
