import { CartesianGrid, LabelList, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { fmtF1, fmtUsd, runKind, type RunSummary } from "./api";

export interface Point {
  name: string; // run id, or label in per-label mode
  kind: string;
  cost: number;
  f1: number;
  n: number;
  f1Std?: number;
  runId?: string;
}

// Categorical slots 1–3 of the validated reference palette (see dataviz palette; the
// first three pass all-pairs CVD checks in both modes), themed via CSS custom
// properties. Shape is the secondary encoding (circle / triangle / square).
const GROUPS = [
  { key: "llm", name: "Agent (LLM planner)", fill: "var(--series-1)", shape: "circle" as const },
  { key: "baseline", name: "Pure LLM (code-gen, raw rows)", fill: "var(--series-3)", shape: "triangle" as const },
  { key: "fixed", name: "Fixed plan (no LLM)", fill: "var(--series-2)", shape: "square" as const },
];

export function toPoints(runs: RunSummary[], evaluator: string, perLabel: boolean): Record<string, Point[]> {
  const scored = runs.filter((r) => r.status === "ok" && r.scores[evaluator]);
  const groupOf = (r: RunSummary) =>
    r.role === "llm_baseline" ? "baseline" : r.plan_source === "planner" ? "llm" : "fixed";
  const out: Record<string, Point[]> = { llm: [], baseline: [], fixed: [] };
  if (!perLabel) {
    for (const r of scored)
      out[groupOf(r)].push({ name: r.label ?? r.run_id, kind: runKind(r), cost: r.totals.cost_usd ?? 0,
        f1: r.scores[evaluator].f1, n: 1, runId: r.run_id });
    return out;
  }
  const byLabel = new Map<string, RunSummary[]>();
  for (const r of scored) {
    const key = `${groupOf(r)}|${r.label ?? "(no label)"}`;
    byLabel.set(key, [...(byLabel.get(key) ?? []), r]);
  }
  for (const [key, rs] of byLabel) {
    const [group, label] = key.split("|");
    const f1s = rs.map((r) => r.scores[evaluator].f1);
    const mean = f1s.reduce((a, b) => a + b, 0) / f1s.length;
    const std = f1s.length > 1 ? Math.sqrt(f1s.reduce((a, b) => a + (b - mean) ** 2, 0) / (f1s.length - 1)) : 0;
    out[group].push({ name: label, kind: runKind(rs[0]), n: rs.length, f1: mean, f1Std: std,
      cost: rs.reduce((a, r) => a + (r.totals.cost_usd ?? 0), 0) / rs.length });
  }
  return out;
}

/** A no-LLM comparison level: mean F1 of one floor or reference plan over the filtered runs. */
export interface Baseline {
  role: "floor" | "reference";
  plan: string;
  f1: number;
  n: number;
}

/** One horizontal line per floor / reference plan, so the agent's points read as
 *  "where between floor and reference". Follows the table filters like the points do. */
export function toBaselines(runs: RunSummary[], evaluator: string): Baseline[] {
  const groups = new Map<string, { role: Baseline["role"]; f1s: number[] }>();
  for (const r of runs) {
    if (r.status !== "ok" || !r.scores[evaluator] || (r.role !== "floor" && r.role !== "reference")) continue;
    const plan = (r.fixed_plan ?? "?").replace(/\.json$/, "");
    const g = groups.get(plan) ?? { role: r.role, f1s: [] };
    g.f1s.push(r.scores[evaluator].f1);
    groups.set(plan, g);
  }
  return [...groups].map(([plan, g]) => ({ role: g.role, plan, n: g.f1s.length,
    f1: g.f1s.reduce((a, b) => a + b, 0) / g.f1s.length })).sort((a, b) => a.f1 - b.f1);
}

/** Direct labels that would overlap an already placed one are skipped (the tooltip
 *  and the table still carry every point). Recharts may call a label renderer more
 *  than once per point, so placements are keyed by point, not appended. */
type Placed = Map<string, { x: number; y: number }>;
function makeLabel(placed: Placed, group: string) {
  return function Label(props: { x?: number | string; y?: number | string; value?: unknown }) {
    const x = Number(props.x), y = Number(props.y);
    if (!Number.isFinite(x) || !Number.isFinite(y) || props.value == null) return null;
    const key = `${group}|${String(props.value)}`;
    for (const [k, p] of placed) if (k !== key && Math.abs(p.y - y) < 14 && Math.abs(p.x - x) < 140) return null;
    placed.set(key, { x, y });
    return (
      <text x={x + 10} y={y + 4} fill="var(--text-secondary)" fontSize={12}>
        {String(props.value)}
      </text>
    );
  };
}

/** Round F1 ticks: the smallest step that covers the data in at most 6 intervals. */
function f1Ticks(values: number[]): number[] {
  const lo = Math.min(...values), hi = Math.max(...values);
  for (const step of [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]) {
    let a = Math.floor(lo / step) * step, b = Math.ceil(hi / step) * step;
    if (b - a < 2 * step - 1e-9) { a -= step; b += step; }
    if ((b - a) / step <= 6 + 1e-9) {
      const ticks: number[] = [];
      for (let t = Math.max(0, a); t <= Math.min(1, b) + 1e-9; t += step) ticks.push(Number(t.toFixed(4)));
      return ticks;
    }
  }
  return [0, 0.25, 0.5, 0.75, 1];
}

function TooltipBody({ active, payload }: { active?: boolean; payload?: { payload: Point }[] }) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="tooltip">
      <div className="tooltip-title">{p.name}</div>
      <div className="muted">{p.kind}</div>
      <div>F1 {fmtF1(p.f1)}{p.n > 1 ? ` ± ${fmtF1(p.f1Std)} (n=${p.n})` : ""}</div>
      <div>cost {fmtUsd(p.cost)}{p.n > 1 ? " mean per run" : ""}</div>
      {p.runId && <div className="muted">click to open</div>}
    </div>
  );
}

export default function CostF1Chart({ points, baselines, evaluator, perLabel, onPick }: {
  points: Record<string, Point[]>;
  baselines: Baseline[];
  evaluator: string;
  perLabel: boolean;
  onPick: (runId: string) => void;
}) {
  const all = GROUPS.flatMap((g) => points[g.key] ?? []);
  if (all.length === 0) return <p className="muted">No successful runs with {evaluator} scores match the filters.</p>;
  const placed: Placed = new Map();
  const ticks = f1Ticks([...all.map((p) => p.f1), ...baselines.map((b) => b.f1)]);
  const decimals = ticks.length > 1 && ticks[1] - ticks[0] < 0.01 ? 3 : 2;
  return (
    <div className="chart" role="img" aria-label={`Cost versus ${evaluator} F1 per ${perLabel ? "label" : "run"}; same data in the table below`}>
      <ResponsiveContainer width="100%" height={340}>
        <ScatterChart margin={{ top: 16, right: 96, bottom: 28, left: 8 }}>
          <CartesianGrid stroke="var(--grid)" strokeDasharray="0" vertical={false} />
          <XAxis type="number" dataKey="cost" name="cost" tickFormatter={(v: number) => fmtUsd(v)}
            stroke="var(--axis)" tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
            label={{ value: "cost per run (USD)", position: "insideBottom", offset: -16, fill: "var(--text-secondary)", fontSize: 12 }} />
          <YAxis type="number" dataKey="f1" name="F1" width={56}
            domain={[ticks[0], ticks[ticks.length - 1]]} ticks={ticks} interval={0}
            tickFormatter={(v: number) => v.toFixed(decimals)} stroke="var(--axis)" tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
            label={{ value: `F1 (${evaluator})`, angle: -90, position: "insideLeft", fill: "var(--text-secondary)", fontSize: 12 }} />
          <Tooltip content={<TooltipBody />} cursor={{ stroke: "var(--axis)", strokeDasharray: "3 3" }} />
          <Legend verticalAlign="top" align="left" height={28} wrapperStyle={{ fontSize: 13 }}
            formatter={(value: string) => <span style={{ color: "var(--text-primary)" }}>{value}</span>} />
          {baselines.map((b, i) => (
            // Labels alternate above / below the line so two close levels stay readable.
            <ReferenceLine key={b.plan} y={b.f1} stroke={b.role === "floor" ? "var(--axis)" : "var(--text-secondary)"}
              strokeDasharray={b.role === "floor" ? "2 4" : "6 3"} strokeWidth={1.5} ifOverflow="extendDomain"
              label={{ value: `${b.role === "floor" ? "floor" : "ref"} ${b.plan} ${fmtF1(b.f1)}${b.n > 1 ? ` (n=${b.n})` : ""}`,
                position: i % 2 === 0 ? "insideBottomRight" : "insideTopRight", fill: "var(--text-secondary)", fontSize: 11 }} />
          ))}
          {GROUPS.map((g) => (
            <Scatter key={g.key} name={g.name} data={points[g.key]} fill={g.fill} shape={g.shape}
              stroke="var(--surface-1)" strokeWidth={2} isAnimationActive={false}
              onClick={(d: unknown) => {
                const id = (d as { payload?: Point }).payload?.runId;
                if (id) onPick(id);
              }}
              style={{ cursor: perLabel ? "default" : "pointer" }}>
              {perLabel && <LabelList dataKey="name" content={makeLabel(placed, g.key)} />}
            </Scatter>
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}
