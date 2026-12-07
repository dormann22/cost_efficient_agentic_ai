// Types and calls for the local API (app/backend/server.py).

export type Overrides = Record<string, unknown>;

export interface Options {
  datasets: {
    name: string; task: string; target_column: string; has_frozen_split: boolean;
    /** Results lines: the floor plan and, per evaluator, the matching handmade reference. */
    floor_plan: string | null; reference_plans: Record<string, string>;
  }[];
  plans: string[];
  ops: { name: string; description: string }[];
  evaluators: { name: string; version: string }[];
  node_order: string[];
  context_sections: string[];
  context_formats: string[];
  reasoning_efforts: (string | null)[];
  tiers: string[];
  priced_models: string[];
  defaults: Record<string, unknown>;
  budget_usd_per_run: number;
  git: { git_commit: string | null; git_dirty: boolean | null };
  /** Test suites (suites/<name>.yaml) the "Full test" card can run. */
  suites: { name: string; version: number; description: string }[];
}

export interface SuiteEstimate {
  name: string;
  version: number;
  description: string;
  dataset: string;
  command: string;
  entries: { label: string; repeats: number; skipped: string | null; overrides: Overrides; estimate: Omit<Estimate, "command"> | null }[];
  total_runs: number;
  cost_total_usd: number;
  priced: boolean;
}

export interface Estimate {
  command: string;
  planner: boolean;
  input_tokens: number;
  output_tokens: number;
  output_tokens_source: string | null;
  cost_per_run_usd: number;
  cost_total_usd: number;
  model: string | null;
  priced: boolean;
}

export interface RunEvent {
  node: string;
  event: string;
  ts: string;
  latency_s?: number;
  error?: string;
  reason?: string;
}

export interface Job {
  id: string;
  command: string;
  label: string | null;
  repeats: number;
  started_at: string;
  status: "running" | "done" | "failed" | "stopped";
  returncode: number | null;
  run_ids: string[];
  suite: string | null;
  /** Suite jobs: the configuration now running. */
  stage: { index: number; of: number; label: string; repeats: number } | null;
  lines: string[];
  live: { run_id: string; run_index: number; node: string | null; event: string | null; events: RunEvent[] } | null;
}

export interface Scores {
  f1: number;
  precision: number;
  recall: number;
  converged?: boolean;
}

export interface RunSummary {
  run_id: string;
  label: string | null;
  started_at: string;
  status: "ok" | "failed";
  failed_node: string | null;
  error: string | null;
  dataset: string;
  nodes: string[];
  plan_source: "planner" | "fixed" | "llm_baseline" | null;
  fixed_plan: string | null;
  /** agent = LLM planner, llm_baseline = pure-LLM code-gen baseline, floor / reference =
   *  fixed plan (by file name), other = nothing ran. */
  role: "agent" | "llm_baseline" | "floor" | "reference" | "other";
  plan_n_steps: number;
  context_sections: string[] | null;
  context_format: string | null;
  context_sample_rows: number | null;
  /** Model that wrote the plan (planner) or the code (llm_baseline). */
  planner_model: string | null;
  reasoning_effort: string | null;
  primary_evaluator: string;
  scores: Record<string, Scores>;
  totals: {
    input_tokens?: number;
    cached_input_tokens?: number;
    cache_write_input_tokens?: number;
    output_tokens?: number;
    reasoning_tokens?: number;
    cost_usd?: number;
    llm_calls?: number;
  };
  git_commit: string | null;
  git_dirty: boolean | null;
}

export interface PlanStep {
  op: string;
  columns: string[];
  params: Record<string, unknown>;
  rationale: string;
}

export interface Call {
  node: string;
  model: string;
  model_id_returned?: string;
  prompt: { system: string; user: string };
  response?: string;
  input_tokens: number;
  cached_input_tokens: number;
  output_tokens: number;
  reasoning_tokens?: number;
  cost_usd: number | null;
  latency_s: number;
  success: boolean;
  error?: string;
}

export interface RunDetail {
  summary: RunSummary;
  record: Record<string, unknown>;
  plan: { steps: PlanStep[] } | null;
  plan_origin: string | null;
  generated_code: string | null;
  calls: Call[];
  events: RunEvent[];
}

export interface DatasetPreview {
  sep: string;
  n_rows: number;
  columns: { name: string; dtype: string; n_unique: number; n_missing: number; values: { value: string; count: number }[] }[];
}

export class ApiError extends Error {}

/** Multipart request (file upload): no JSON content type, the browser sets the boundary. */
async function upload<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(path, { method: "POST", body: form });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail);
  }
  return res.json() as Promise<T>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...init });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail);
  }
  return res.json() as Promise<T>;
}

export interface RunRequest {
  overrides: Overrides;
  label: string | null;
  repeats: number;
  suite?: string | null;
}

export const api = {
  options: () => request<Options>("/api/options"),
  estimate: (body: RunRequest) => request<Estimate>("/api/estimate", { method: "POST", body: JSON.stringify(body) }),
  suiteEstimate: (name: string, overrides: Overrides) =>
    request<SuiteEstimate>(`/api/suites/${encodeURIComponent(name)}/estimate`, {
      method: "POST", body: JSON.stringify({ overrides, label: null, repeats: 1 }) }),
  startJob: (body: RunRequest) => request<Job>("/api/jobs", { method: "POST", body: JSON.stringify(body) }),
  jobs: () => request<Job[]>("/api/jobs"),
  stopJob: (id: string) => request<Job>(`/api/jobs/${id}`, { method: "DELETE" }),
  runs: () => request<RunSummary[]>("/api/runs"),
  run: (id: string) => request<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  previewDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return upload<DatasetPreview>("/api/datasets/preview", form);
  },
  uploadDataset: (file: File, fields: { name: string; target_column: string; positive_class: string; sep: string }) => {
    const form = new FormData();
    form.append("file", file);
    for (const [k, v] of Object.entries(fields)) form.append(k, v);
    return upload<{ name: string; floor_plan: string | null }>("/api/datasets", form);
  },
};

export const fmtUsd = (v: number | null | undefined) =>
  v == null ? "–" : v === 0 ? "$0" : v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(3)}`;
export const fmtF1 = (v: number | null | undefined) => (v == null ? "–" : v.toFixed(4));
export const fmtTime = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });

/** What produced the preprocessing: the planner model, the baseline's code, or the fixed plan file. */
export const runKind = (r: RunSummary) =>
  r.role === "llm_baseline"
    ? `${r.planner_model ?? "LLM"} code-gen, ${r.context_sample_rows ?? "?"} raw rows`
    : r.plan_source === "planner"
    ? `${r.planner_model ?? "planner"}${r.reasoning_effort ? ` (${r.reasoning_effort})` : ""}`
    : r.fixed_plan
      ? `fixed: ${r.fixed_plan.replace(/\.json$/, "")}`
      : r.nodes.join(" → ");
