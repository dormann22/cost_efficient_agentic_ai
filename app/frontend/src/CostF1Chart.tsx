import { CartesianGrid, LabelList, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { fmtF1, fmtUsd, runKind, type RunSummary } from "./api";

export interface Point {
  name: string; // run label, or the configuration label in per-configuration mode
  kind: string;
  cost: number;
  f1: number;
  n: number;
  f1Std?: number;
  runId?: string;
}

// Categorical slots of the validated reference palette (see dataviz palette: the first
// three pass all-pairs CVD checks in both modes), themed via CSS custom properties.
// Shape is the secondary encoding. Fixed plans (no LLM, $0) are not points: they are
// the horizontal floor / reference lines.
const GROUPS = [
  { key: "llm", name: "Agent (LLM planner)", fill: "var(--series-1)", shape: "circle" as const },
  { key: "baseline", name: "Pure LLM (code-gen, raw rows)", fill: "var(--series-3)", shape: "triangle" as const },
];

/** A configuration = label + role (the same label could in principle mean two roles). */
export const groupKey = (r: RunSummary) => `${r.role}|${r.label ?? "(no label)"}`;

const pointGroup = (r: RunSummary) => (r.role === "llm_baseline" ? "baseline" : r.role === "agent" ? "llm" : null);

export function toPoints(runs: RunSummary[], evaluator: string, perLabel: boolean): Record<string, Point[]> {
  const out: Record<string, Point[]> = { llm: [], baseline: [] };
  const scored = runs.filter((r) => r.status === "ok" && r.scores[evaluator] && pointGroup(r));
  if (!perLabel) {
    for (const r of scored)
      out[pointGroup(r)!].push({ name: r.label ?? r.run_id, kind: runKind(r), cost: r.totals.cost_usd ?? 0,
        f1: r.scores[evaluator].f1, n: 1, runId: r.run_id });
    return out;
  }
  const byConfig = new Map<string, RunSummary[]>();
  for (const r of scored) byConfig.set(groupKey(r), [...(byConfig.get(groupKey(r)) ?? []), r]);
  for (const rs of byConfig.values()) {
    const f1s = rs.map((r) => r.scores[evaluator].f1);
    const mean = f1s.reduce((a, b) => a + b, 0) / f1s.length;
    const std = f1s.length > 1 ? Math.sqrt(f1s.reduce((a, b) => a + (b - mean) ** 2, 0) / (f1s.length - 1)) : 0;
    out[pointGroup(rs[0])!].push({ name: rs[0].label ?? "(no label)", kind: runKind(rs[0]), n: rs.length, f1: mean,
      f1Std: std, cost: rs.reduce((a, r) => a + (r.totals.cost_usd ?? 0), 0) / rs.length });
  }
  return out;
}

/** A no-LLM comparison level: mean F1 of one floor or reference plan over the shown runs. */
export interface Baseline {
  role: "floor" | "reference";
  plan: string;
  f1: number;
  n: number;
}

/** One horizontal line per floor / reference plan, so the LLM points read as "where
 *  between floor and reference". Follows the filters like the points do. `onlyPlans`
 *  (from the dataset config: its floor + the reference matching this evaluator)
 *  limits the lines to those; without it every fixed plan shown gets a line. */
export function toBaselines(runs: RunSummary[], evaluator: string, onlyPlans?: string[]): Baseline[] {
  const groups = new Map<string, { role: Baseline["role"]; f1s: number[] }>();
  const allowed = onlyPlans?.length ? new Set(onlyPlans.map((p) => p.replace(/\.json$/, ""))) : null;
  for (const r of runs) {
    if (r.status !== "ok" || !r.scores[evaluator] || (r.role !== "floor" && r.role !== "reference")) continue;
    const plan = (r.fixed_plan ?? "?").replace(/\.json$/, "");
    if (allowed && !allowed.has(plan)) continue;
    const g = groups.get(plan) ?? { role: r.role, f1s: [] };
    g.f1s.push(r.scores[evaluator].f1);
    groups.set(plan, g);
  }
  return [...groups].map(([plan, g]) => ({ role: g.role, plan, n: g.f1s.length,
    f1: g.f1s.reduce((a, b) => a + b, 0) / g.f1s.length })).sort((a, b) => b.f1 - a.f1);
}

const lineStyle = (role: Baseline["role"]) =>
  role === "floor" ? { stroke: "var(--text-secondary)", dash: "2 4" } : { stroke: "var(--text-secondary)", dash: "6 3" };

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

/** The lines' key, below the plot instead of on it: close levels (e.g. two references
 *  0.001 apart) can't overlap here. Ordered top to bottom like the lines. */
function BaselineKey({ baselines }: { baselines: Baseline[] }) {
  if (!baselines.length) return <p className="muted small-text">No floor / reference runs shown.</p>;
  return (
    <ul className="baseline-key">
      {baselines.map((b) => {
        const s = lineStyle(b.role);
        return (
          <li key={b.plan}>
            <svg width="28" height="8" aria-hidden><line x1="0" y1="4" x2="28" y2="4" stroke={s.stroke} strokeWidth="2" strokeDasharray={s.dash} /></svg>
            <span>{b.role}</span> <span className="mono">{b.plan}</span> <strong>{fmtF1(b.f1)}</strong>
            {b.n > 1 && <span className="muted"> (n={b.n})</span>}
          </li>
        );
      })}
    </ul>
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
  if (all.length === 0 && baselines.length === 0)
    return <p className="muted">No successful runs with {evaluator} scores match the filters.</p>;
  const placed: Placed = new Map();
  const ticks = f1Ticks([...all.map((p) => p.f1), ...baselines.map((b) => b.f1)]);
  const decimals = ticks.length > 1 && ticks[1] - ticks[0] < 0.01 ? 3 : 2;
  const maxCost = Math.max(0, ...all.map((p) => p.cost));
  return (
    <>
      <div className="chart" role="img" aria-label={`Cost versus ${evaluator} F1 per ${perLabel ? "configuration" : "run"}; same data in the table below`}>
        <ResponsiveContainer width="100%" height={320}>
          <ScatterChart margin={{ top: 12, right: 150, bottom: 28, left: 8 }}>
            <CartesianGrid stroke="var(--grid)" strokeDasharray="0" vertical={false} />
            <XAxis type="number" dataKey="cost" name="cost" domain={[0, maxCost > 0 ? "auto" : 0.01]} tickFormatter={(v: number) => fmtUsd(v)}
              stroke="var(--axis)" tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
              label={{ value: "cost per run (USD)", position: "insideBottom", offset: -16, fill: "var(--text-secondary)", fontSize: 12 }} />
            <YAxis type="number" dataKey="f1" name="F1" width={56}
              domain={[ticks[0], ticks[ticks.length - 1]]} ticks={ticks} interval={0}
              tickFormatter={(v: number) => v.toFixed(decimals)} stroke="var(--axis)" tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
              label={{ value: `F1 (${evaluator})`, angle: -90, position: "insideLeft", fill: "var(--text-secondary)", fontSize: 12 }} />
            <Tooltip content={<TooltipBody />} cursor={{ stroke: "var(--axis)", strokeDasharray: "3 3" }} />
            <Legend verticalAlign="top" align="left" height={28} wrapperStyle={{ fontSize: 13 }}
              formatter={(value: string) => <span style={{ color: "var(--text-primary)" }}>{value}</span>} />
            {baselines.map((b) => {
              const s = lineStyle(b.role);
              return <ReferenceLine key={b.plan} y={b.f1} stroke={s.stroke} strokeDasharray={s.dash} strokeWidth={1.5} ifOverflow="extendDomain" />;
            })}
            {GROUPS.map((g) => (
              <Scatter key={g.key} name={g.name} data={points[g.key]} fill={g.fill} shape={g.shape}
                stroke="var(--surface-1)" strokeWidth={2} isAnimationActive={false}
                onClick={(d: unknown) => {
                  const id = (d as { payload?: Point }).payload?.runId;
                  if (id) onPick(id);
                }}
                style={{ cursor: perLabel ? "default" : "pointer" }}>
                <LabelList dataKey="name" content={makeLabel(placed, g.key)} />
              </Scatter>
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <BaselineKey baselines={baselines} />
    </>
  );
}
