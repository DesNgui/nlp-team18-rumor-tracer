export type Flags = Record<string, 0 | 1 | null>;
/** A: team member first · B: AI only · U: a chain the visitor submitted */
export type Lane = "A" | "B" | "U";
export type ChangeKind = "contradiction" | "addition" | "omission";
/** From the team flags: changed here (new), carried from an earlier hop (inherited), restored (corrected), none. */
export type ChangeStatus = "new" | "inherited" | "corrected" | "faithful";
export interface Change { overall: ChangeStatus | null; by_kind: Record<ChangeKind, ChangeStatus | null> }

/** Message-level baseline scores for one hop: {model: {context: {scores, thresholds}}}, keys like "root_addition". */
export type BaselineContext = "both" | "parent" | "root";
export type HopBaselines = Record<string, Partial<Record<BaselineContext, {
  scores: Record<string, number | null>; thresholds: Record<string, number>;
}>>>;
export interface BaselineModel { model: string; name: string }
export interface BaselineSummary {
  run: string;
  models: BaselineModel[];
  auroc: { model: string; name: string; context: BaselineContext; mean_auroc: number | null;
    ci95: [number, number] | null; macro_f1: number | null }[];
}

/* Ko Ko's fixed-split work (annotation review, frozen split, Qwen claims, ClaimDriftNet V7). */
export type SplitName = "train" | "dev" | "test";
export interface Correction {
  row_id: string; field: string; old: number; new: number; reason: string;
  reference_evidence: string; child_evidence: string;
}
export interface ClaimMatch { claim_id: string; text: string; similarity: number }
export type Mismatch = "numbers" | "dates" | "negation" | "hedging";
export interface Claim {
  claim_id: string; text: string; evidence: { start: number; end: number; text: string } | null;
  parent_matches: ClaimMatch[]; root_matches: ClaimMatch[];
  parent_mismatch: Mismatch[]; root_mismatch: Mismatch[];
}
/** V7 seven-family average: warning ranks (0-1, higher = more suspicious) and its 20% review queue. */
export interface V7Scores {
  split: "dev" | "test"; ranks: Record<string, number>; max: number;
  queue_position: number; queue_size: number; queue_slots: number; in_queue: boolean;
}
export interface KeyClaims {
  rows: { claim_id: string; text: string; why: string[] }[];
  cols: { row_id: string; hop: number; chain_label: Lane; cells: (number | null)[] | null }[];
}
export interface Results {
  available: boolean;
  versions?: { name: string; dev_f1: number | null; test_f1: number | null; kind: "baseline" | "claimdriftnet"; primary?: boolean }[];
  v7_flags?: Record<string, { caught: number; false_alarms: number; missed: number; f1: number }>;
  v7_without_hop4?: number;
  workload?: { n: number; positives: number; V6: number[]; V7: number[] };
  paired?: { label: string; group: string; model?: string; single_context?: "parent" | "root"; difference: number; ci95: [number, number]; messages: number }[];
  v7_vs_v6?: { difference: number; ci95: [number, number] };
  split?: Record<string, number>;
  corrections?: { messages: number; flags: number };
}

export interface HopSummary {
  row_id: string;
  chain_id: string;
  chain_label: Lane;
  change: Change;
  v7_max?: number | null;
  corrected?: boolean;
  hop: number;
  author: string;
  model: string;
  model_version: string;
  child_text: string;
  child_words: number;
  words_vs_parent: number | null;
  root_similarity: number;
  parent_similarity: number;
  number_retention: number | null;
  new_numbers: string[];
  labels: Flags;
  parent_change: 0 | 1 | null;
  root_change: 0 | 1 | null;
  status: string;
}

export interface Source {
  seed_id: string;
  assigned_to: string;
  source_group: string;
  source_url: string;
  publisher: string;
  title: string;
  published_date: string;
  root_text: string;
  root_words: string;
  split?: SplitName | null;
}

export interface ChainSummary {
  chain_id: string;
  hops: number;
  final_root_similarity: number;
  final_number_retention: number | null;
  root_changes_flagged: number;
  hops_labelled: number;
}

export interface SeedRow extends Source {
  chains: Partial<Record<"A" | "B", ChainSummary>>;
}

export interface SeedDetail {
  source: Source;
  chains: Partial<Record<Lane, HopSummary[]>>;
}

export interface Segment {
  op: "equal" | "insert" | "delete";
  text: string;
}

export interface NumberCheck {
  reference_numbers: string[];
  kept: string[];
  dropped: string[];
  new: string[];
  retention: number | null;
}

export interface HopDetail extends HopSummary {
  seed_id: string;
  chain_type: string;
  prompt_id: string;
  prompt_template: string;
  notes: string;
  root_text: string;
  parent_text: string;
  diff_vs_parent: Segment[];
  diff_vs_root: Segment[];
  numbers_vs_parent: NumberCheck;
  numbers_vs_root: NumberCheck;
  facts_vs_parent: FactCompare;
  facts_vs_root: FactCompare;
  baselines: HopBaselines | null;
  split?: SplitName | null;
  corrections?: Correction[];
  claims: Claim[] | null;
  v7?: V7Scores | null;
}

export type FactKind = "number" | "time" | "name";
export type FactStatus = "kept" | "changed" | "dropped";
export interface Span { text: string; start: number; end: number }

/** Each reference fact followed into the hop, plus facts only the hop has. */
export interface FactCompare {
  facts: { kind: FactKind; ref: { text: string; key: string }; status: FactStatus; tgt: Span | null }[];
  new: { kind: FactKind; tgt: Span }[];
  counts: { kept: number; changed: number; dropped: number; new: number };
}

/** Every fact in the original, followed through each hop of both chains. */
export interface FactMatrix {
  rows: { kind: FactKind; text: string; key: string }[];
  chains: Partial<Record<Lane, {
    row_id: string; hop: number;
    cells: { status: FactStatus; text: string | null }[];
    new: string[];
  }[]>>;
}

export interface Meta {
  report: {
    imported_at?: string;
    hops?: number;
    seeds_with_hops?: number;
    complete_chains?: number;
    hops_fully_labelled?: number;
    warnings?: { kind: string; where: string; message: string }[];
  };
  models: { model: string; model_version: string }[];
  members: string[];
  source_groups: string[];
  scorers: { name: string; description: string; kind: string }[];
  baselines: BaselineSummary | null;
  live_models: BaselineModel[];
  final?: { split: Record<SplitName, number>; corrections: { messages: number; flags: number }; claims: number; v7_messages: number };
}

export interface Agg {
  n: number;
  words: number | null;
  words_vs_parent: number | null;
  root_similarity: number | null;
  parent_similarity: number | null;
  number_retention: number | null;
  new_numbers_rate: number | null;
  n_labelled: number;
  flag_rates: Record<string, number | null> | null;
  change_counts: Record<ChangeStatus, number>;
}

export interface Stats {
  by_hop: (Agg & { chain_label: "A" | "B"; hop: number })[];
  by_model: (Agg & { model: string })[];
  baselines: BaselineSummary | null;
}

/** POST /api/analyze: a submitted chain, shaped like a seed so the same views can show it. */
export interface AnalyzeResult extends SeedDetail {
  hops: Record<string, HopDetail>;
  facts: FactMatrix;
  baseline_models: BaselineModel[];
}

export interface ScoreResult {
  scorer: string;
  parent: Record<string, number | null>;
  root: Record<string, number | null>;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} returned ${r.status}. Is the API running? (python -m rumor_tracer serve)`);
  return r.json();
}

export const api = {
  meta: () => get<Meta>("/api/meta"),
  seeds: () => get<SeedRow[]>("/api/seeds"),
  seed: (id: string) => get<SeedDetail>(`/api/seeds/${id}`),
  hop: (id: string) => get<HopDetail>(`/api/hops/${id}`),
  facts: (seedId: string) => get<FactMatrix>(`/api/seeds/${seedId}/facts`),
  keyClaims: (seedId: string) => get<KeyClaims>(`/api/seeds/${seedId}/keyclaims`),
  results: () => get<Results>("/api/results"),
  stats: () => get<Stats>("/api/stats"),
  score: (id: string, scorer: string) => get<ScoreResult>(`/api/hops/${id}/score?scorer=${scorer}`),
  analyze: async (root_text: string, hops: string[], labels: string[]): Promise<AnalyzeResult> => {
    const r = await fetch("/api/analyze", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_text, hops, labels }),
    });
    if (!r.ok) {
      const detail = await r.json().catch(() => null);
      throw new Error(typeof detail?.detail === "string" ? detail.detail : `The server returned ${r.status}.`);
    }
    return r.json();
  },
};
