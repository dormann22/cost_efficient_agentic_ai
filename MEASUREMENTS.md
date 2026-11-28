# Measurement log

Every time the agent, profiler, executor, etc. gains a feature or step that changes
what can be measured, it gets an entry here: what to measure, how to run it, and the
commit it was measured at. This is the list of "things the thesis needs numbers for" —
CLAUDE.local.md holds the rules, this file holds the measurement points.

Statuses: `pending` (not reached yet) → `ready` (code exists, not measured) →
`measured` (results filled in) → `superseded` (code changed, re-measure under a new entry).

An entry is only `measured` with a commit hash and a clean working tree at run time —
otherwise the numbers can't be reproduced.

## Entry template

```markdown
### M<n> — <short name>
- **Status:** pending | ready | measured | superseded
- **Added:** <date> — **Roadmap:** item <n>
- **What changed:** <the feature/step that makes this measurable>
- **Measure:** <metrics: tokens in/cached/out, $, latency, F1/precision/recall, failure rate, …>
- **Compare against:** <earlier entries / baselines, e.g. M1, floor, base LLM>
- **Configurations:** <which nodes / sub-steps on or off for each variant>
- **How to run:**
  `<exact command, incl. config overrides>`
- **Repeats:** <n>
- **Commit:** <hash, filled in when measured>
- **Results:** <link to logs/… or a small table; mean ± std>
- **Notes:** <surprises, anything that invalidates comparison>
```

## Entries

### M1 — Linear graph: context → planner → executor → evaluator
- **Status:** ready — code at `a4008bd` (branch `evaluators-and-baselines`: floor plan, logreg evaluator, tree/logreg references). Measure on a clean tree; fill in the commit the runs report.
- **Added:** 2026-10-26 — **Roadmap:** items 6–12 (measure in Phase 1b, item 15)
- **What changed:** first end-to-end LangGraph pipeline, one gpt-4o planner call
  (JSON mode), op library executor fit on train, fixed RF evaluator.
- **Measure:** F1 for both evaluators (+ logreg `converged`), tokens (in / cached / out), $ per run, latency per node, plan parse
  success rate (`failed_node == "planner"`), executor/evaluator failure rate, plan size
  (`plan_n_steps`), F1 / precision / recall.
- **Compare against:** base LLM (`baseline/`, after update), floor (`M1-floor`, runs
  `plans/adult_floor_v1.json`), handmade references (`M1-ref-tree` runs
  `plans/adult_tree_v1.json`, `M1-ref-logreg` runs `plans/adult_logreg_v1.json`). Scored by `rf-v1` (primary) and `logreg-v1`
  (secondary, preprocessing-sensitive): report both.
- **Configurations:**
  - `M1-full`: context (schema + target + 5 sample rows) + planner + executor + evaluator
  - `M1-floor`: executor runs `plans/adult_floor_v1.json` (ordinal-encode every text column, nothing else; deterministic, 1 repeat)
  - `M1-ref-tree`: executor runs `plans/adult_tree_v1.json` (handmade, no scaling — reference for rf; deterministic, 1 repeat)
  - `M1-ref-logreg`: executor runs `plans/adult_logreg_v1.json` (handmade + standard scaling — reference for logreg; deterministic, 1 repeat)
  - `M1-schema-only`: context without sample rows (`context.sections=[schema,target]`)
  - `M1-no-context`: planner without any dataset description
- **How to run** (from repo root, venv active; PowerShell quoting):
  ```powershell
  python scripts/run_linear.py --repeats 5 --label M1-full
  python scripts/run_linear.py --repeats 1 --label M1-floor --set "pipeline.nodes=[executor,evaluator]" --set "pipeline.fixed_plan=adult_floor_v1.json"
  python scripts/run_linear.py --repeats 1 --label M1-ref-tree --set "pipeline.nodes=[executor,evaluator]" --set "pipeline.fixed_plan=adult_tree_v1.json"
  python scripts/run_linear.py --repeats 1 --label M1-ref-logreg --set "pipeline.nodes=[executor,evaluator]" --set "pipeline.fixed_plan=adult_logreg_v1.json"
  python scripts/run_linear.py --repeats 5 --label M1-schema-only --set "context.sections=[schema,target]"
  python scripts/run_linear.py --repeats 5 --label M1-no-context --set "pipeline.nodes=[planner,executor,evaluator]"
  ```
  Results land in `logs/runs.jsonl` (filter by `label`); per-run detail in `logs/runs/<run_id>/`.
- **Repeats:** 5 (1 for the deterministic fixed-plan variants: floor, ref-tree, ref-logreg). Expected spend: ≈ $0.01 per planner run → < $0.20 total.
- **Commit:** —
- **Results:** —
- **Notes:** smoke runs on a dirty tree (2026-10-26, not valid measurements): full
  F1 0.7043, 1,738 in / 405 out tokens, $0.0084; no-planner F1 0.7045. Floor smoke
  (2026-11-28, dirty tree): F1 0.7011 (P 0.774 / R 0.641). **The whole floor → reference
  range is ~0.003 F1 with RF on Adult** — RF barely reacts to preprocessing, so quality
  differences between configs may be within noise. → logreg secondary evaluator
  added; smoke (2026-11-28, dirty tree) rf / logreg: floor 0.7011 / 0.4868, handmade
  0.7045 / 0.6579 (logreg not converged on either — the handmade plan doesn't scale).
  → split into `adult_tree_v1` (= old manual plan) and `adult_logreg_v1` (+ scaling):
  smoke rf / logreg 0.7045 / 0.6579 vs 0.7053 / 0.6600 (converged).
