# Measurement log

Every time the agent, profiler, executor, etc. gains a feature or step that changes
what can be measured, it gets an entry here: what to measure, how to run it, and the
commit it was measured at. This is the list of "things the thesis needs numbers for" —
CLAUDE.local.md holds the rules, this file holds the measurement points.

Statuses: `pending` (not reached yet) → `ready` (code exists, not measured) →
`measured` (results filled in) → `superseded` (code changed, re-measure under a new entry).

An entry is only `measured` with a commit hash and a clean working tree at run time —
otherwise the numbers can't be reproduced.

## Full test (`suites/full_test.yaml`)

The configurations that make up the current comparison, runnable in one go on any
dataset: `python scripts/run_suite.py --suite full_test [--set data.active=<name>]`
(or **Full test** on the Run tab; `--dry-run` lists what would run). Each run keeps its
entry label (`M1-floor`, `M3-stats`, …) and records `suite: {name, version}` in
`run.json`. Entries whose dataset placeholder is missing (e.g. no handmade reference
for an uploaded dataset) are skipped and listed.

What is in it is decided per measurement point: when an entry here becomes `ready`,
decide whether its configuration(s) join `full_test`; on every change bump the suite's
`version` and add a changelog line in the file. Measured entries say which suite
version (if any) produced their numbers.

| Suite version | Date | Contents |
|---|---|---|
| v1 | 2026-12-07 | M1 floor / ref-tree / ref-logreg (×1), M1 schema-only / full, M3 stats / stats-samples, M5 100 / 1000 / 5000 rows (×5) — 10 configurations, 38 runs on Adult, ≈ $2.84 cache-free estimate (the same round observed ≈ $0.95 with prompt caching) |
| v2 | 2026-12-07 | as v1, but M5-llm-baseline-5000 ×2 instead of ×5 (cost: it was ≈ 76 % of v1) — 35 runs on Adult, ≈ $1.54 cache-free estimate |

Not in it (yet): M2 context formats (serialization-only ablation, not a per-dataset
comparison), M4 feature-engineering ops (`pending`).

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
- **Status:** measured — 2026-12-07
- **Added:** 2026-10-26 — **Roadmap:** items 6–12 (measure in Phase 1b, item 15)
- **What changed:** first end-to-end LangGraph pipeline, one planner call (JSON mode;
  **gpt-6.2-sol, reasoning_effort=low since 2026-11-28**, was gpt-4o), op library
  executor fit on train, fixed RF + logreg evaluators.
- **Measure:** F1 for both evaluators (+ logreg `converged`), tokens (in / cached / out), $ per run, latency per node, plan parse
  success rate (`failed_node == "planner"`), executor/evaluator failure rate, plan size
  (`plan_n_steps`), F1 / precision / recall.
- **Compare against:** base LLM (M5, the `llm_baseline` node), floor (`M1-floor`, runs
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
- **Commit:** `a0b2720` (clean `main`)
- **Results:**
  | config | runs ok | rf F1 | logreg F1 | input tok | output tok | cost 1st run | cost cache-free | latency |
  |---|---|---|---|---|---|---|---|---|
  | M1-floor | 1/1 | 0.7011 | 0.4868 (not conv.) | – | – | $0 | $0 | 4.5 s |
  | M1-ref-tree | 1/1 | 0.7045 | 0.6579 (not conv.) | – | – | $0 | $0 | 4.8 s |
  | M1-ref-logreg | 1/1 | 0.7053 | 0.6600 | – | – | $0 | $0 | 2.1 s |
  | M1-schema-only | 5/5 | 0.7024 ± 0.0018 | 0.6571 ± 0.0083 | 843 | 434 | $0.0065 | $0.0060 | 10.5 s |
  | M1-full | 5/5 | 0.7030 ± 0.0004 | 0.6587 ± 0.0002 | 1,107 | 496 | $0.0076 | $0.0072 | 9.8 s |

  2026-12-07, clean tree `a0b2720`, gpt-6.2-sol (reasoning_effort low, 0 reasoning
  tokens). Mean ± std over runs; "cost 1st run" = the uncached first repeat; later
  repeats read the prompt from cache (≈ $0.005). "cache-free" = mean tokens × list
  price ($2 / $10 per M). Latency = sum of node latencies incl. the evaluator.
- **Notes:** ⚠ **Model changed 2026-11-28:** gpt-4o → gpt-6.2-sol (reasoning model,
  temperature can't be set → real LLM-side variance). Smoke 2026-11-28 (`f5246b1`
  minus the dirty-check fix): rf 0.7032 / logreg 0.6586 (converged), 1,107 in (1,104
  cache-written) / 478 out / 0 reasoning tokens, $0.0075, 6.9 s, 8 steps.
  ⚠ **Prompt cache confounds repeats:** the first call writes the prompt to cache
  (1.25× input price); identical repeats within ~30 min read it at $0.10/M. With a
  fixed sampling seed the M1 prompt is identical across repeats, so runs 2–5 will be
  cheaper than run 1. Report observed cost *and* a cache-free cost re-priced from the
  logged token counts (`input_tokens`, `cached_input_tokens`,
  `cache_write_input_tokens` are all in `calls.jsonl`).
  ⚠ **Context format changed 2026-11-28:** M1 now runs with the default
  `context.format: text` (one line per column + CSV sample rows); the 2026-10-26 smoke
  runs used indented JSON (`json_pretty`), so their token counts are not comparable
  to M1. `run.json` records `context_format` from now on.
  Smoke runs on a dirty tree (2026-10-26, not valid measurements): full
  F1 0.7043, 1,738 in / 405 out tokens, $0.0084; no-planner F1 0.7045. Floor smoke
  (2026-11-28, dirty tree): F1 0.7011 (P 0.774 / R 0.641). **The whole floor → reference
  range is ~0.003 F1 with RF on Adult** — RF barely reacts to preprocessing, so quality
  differences between configs may be within noise. → logreg secondary evaluator
  added; smoke (2026-11-28, dirty tree) rf / logreg: floor 0.7011 / 0.4868, handmade
  0.7045 / 0.6579 (logreg not converged on either — the handmade plan doesn't scale).
  → split into `adult_tree_v1` (= old manual plan) and `adult_logreg_v1` (+ scaling):
  smoke rf / logreg 0.7045 / 0.6579 vs 0.7053 / 0.6600 (converged).

### M2 — Compact context format (serialization only, same content)
- **Status:** ready
- **Added:** 2026-11-28 — **Roadmap:** item 16a (pulled forward from Phase 2, done 2026-11-28)
- **What changed:** knob `context.format` (`format_context` in `nodes/context.py`)
  choosing how the *same* context is serialized into the planner prompt: `text` (one
  line per column + sample rows as CSV) — **the new default since 2026-11-28** —,
  `json_compact` (no whitespace), `json_pretty` (indented JSON, the default before).
  Logs stay human-readable regardless: full prompts are in `calls.jsonl`, and a small
  viewer script can pretty-print any run's context.
- **Measure:** input tokens and $ per planner call; F1 (rf + logreg); plan parse
  success; whether the plan still handles details the format could hide (e.g. leading
  spaces in `" Private"` are less visible in CSV than in quoted JSON strings).
- **Compare against:** M1-full (now = `text`), same context sections and sample rows.
- **Configurations:** `M2-json-pretty` (old format), `M2-json-compact` (5 repeats
  each), vs M1-full (`text`).
- **How to run:**
  ```powershell
  python scripts/run_linear.py --repeats 5 --label M2-json-pretty --set context.format=json_pretty
  python scripts/run_linear.py --repeats 5 --label M2-json-compact --set context.format=json_compact
  ```
- **Repeats:** 5
- **Commit:** —
- **Results:** —
- **Notes:** rendered real Adult planner prompt (system + user, o200k tokenizer, no
  LLM call): json_pretty 1,727 → json_compact 1,307 → text 1,097 tokens (−36 %).
  Earlier offline estimate on the logged M1 smoke prompt:
  context block 1,015 tokens pretty → 594 compact JSON → 377 text (−63 %); whole user
  prompt 1,456 tokens, so ≈ −37 % planner input. Pure serialization effect — must be
  measured separately from the profiler (content change) so the two aren't conflated.

### M3 — Profiler-lite: `stats` context section (metadata instead of rows)
- **Status:** measured — 2026-12-07
- **Added:** 2026-12-06 — **Roadmap:** Demo D1 (pulls part of Phase 2 item 16 forward)
- **What changes:** new switchable context section `stats`, train rows only, no raw
  rows: per column missing % and sentinel tokens (`?`, empty, `NA`, `null`, `unknown`, …,
  compared after stripping like `replace_missing_sentinel`), cardinality, numeric
  range / mean / std / skew, text columns' top 5 values + stray-whitespace flag +
  numeric-like share; target class balance. Text format: one line per column, merged
  with the dtype when `schema` is on; zero missing shares are left out.
- **Measure:** F1 (rf + logreg), planner input tokens, $ per run, latency, plan
  failure rate, plan size.
- **Compare against:** M1-full (schema + target + 5 samples), M1-schema-only, M5
  (pure LLM with raw rows), floor and references.
- **Configurations:** `M3-stats` (schema + target + stats, no rows), `M3-stats-samples`
  (schema + target + stats + 5 samples).
- **How to run** (PowerShell quoting):
  ```powershell
  python scripts/run_linear.py --repeats 5 --label M3-stats --set "context.sections=[schema,target,stats]"
  python scripts/run_linear.py --repeats 5 --label M3-stats-samples --set "context.sections=[schema,target,stats,samples]"
  ```
- **Repeats:** 5. Expected spend ≈ $0.008 per run → < $0.10 total.
- **Commit:** `a0b2720` (clean `main`)
- **Results:**
  | config | runs ok | rf F1 | logreg F1 | input tok | output tok | cost 1st run | cost cache-free | latency |
  |---|---|---|---|---|---|---|---|---|
  | M3-stats | 5/5 | **0.7077 ± 0.0005** | **0.6596 ± 0.0002** | 1,468 | 417 | $0.0077 | $0.0071 | 8.8 s |
  | M3-stats-samples | 5/5 | 0.7079 ± 0.0000 | 0.6595 ± 0.0000 | 1,732 | 479 | $0.0091 | $0.0083 | 9.7 s |

  Same setup as M1 (`a0b2720`). Metadata only, no raw row: rf above both handmade
  references (0.7045 / 0.7053), logreg at the logreg reference (0.6600), most stable
  config. Adding 5 sample rows changes nothing in quality, costs +18 % input tokens.
- **Notes:** Adult stats context = 832 tokens (text). Smoke 2026-12-07 (dirty tree,
  `M3-stats` config): rf 0.7079 / logreg 0.6595, 1,468 in / 407 out tokens, $0.0077,
  7-step plan (drops fnlwgt + education, sentinel → impute, one-hot, log, scale).
  ⚠ On Adult the stats context costs *more* than 5 sample rows (1,468 vs 1,107 planner
  input tokens): metadata cost scales with columns (+ top values), sample cost with
  rows × columns — the saving is against large raw samples (M5), not against 5 rows.

### M4 — Feature-engineering ops (path A)
- **Status:** pending
- **Added:** 2026-11-30 — **Roadmap:** Phase 1c, items 15a–15c (after M1)
- **What changes:** new declarative, train-fitted feature ops in the op library
  (proposed: `combine`, `indicator`, `frequency_encode`, `group_stat`, `rare_group`);
  the planner can create features, still as strict JSON. Off by default.
- **Measure:** F1 (rf + logreg), plan size, planner input tokens (longer op list) and
  output/reasoning tokens, $ per run, executor failure rate (new ops = new ways to fail).
- **Compare against:** M1-full (same agent, default ops); handmade FE references
  (`adult_tree_fe_v1`, `adult_logreg_fe_v1`) vs the M1 references.
- **Configurations:** `M4-fe` (default ops + FE ops), `M4-ref-tree-fe`,
  `M4-ref-logreg-fe`; M1-full is the "without" arm.
- **How to run:** (once the ops exist) `--set "ops.enabled=[...default..., combine, indicator, ...]"`
- **Repeats:** 5 (1 for the fixed reference plans)
- **Commit:** —
- **Results:** —
- **Notes:** expected effect on Adult is small for rf (trees learn interactions),
  possibly larger for logreg; the real test is a dirtier / private dataset.

### M5 — Pure-LLM code-gen baseline (base LLM), row-count sweep
- **Status:** measured — 2026-12-07
- **Added:** 2026-12-06 — **Roadmap:** Demo D2 / Phase 1b item 13
- **What changes:** graph node `llm_baseline`: k raw train rows in the prompt (context
  node restricted to `sections=[samples]`, nothing else), the model writes pandas
  `fit(train)` / `transform(df)` code (prompts `llm_baseline_{system,user}_v1.md`), a
  subprocess harness runs it (`fit` on train rows only — no leakage by construction —
  `transform` on all rows, timeout, API keys scrubbed from the env), the shared
  evaluators score it. Same logging as the agent; role `llm_baseline` in the UI, the
  generated code is in `run.json` (`generated_code`) and `logs/runs/<id>/llm_baseline/`.
- **Measure:** F1 (rf + logreg), input / output tokens, $, latency, code failure rate
  (`failed_node == "llm_baseline"`: exceptions, dropped rows, changed target; non-numeric
  / NaN output fails at the evaluator).
- **Compare against:** M1-full, M1-schema-only, M3-stats, floor and references.
- **Configurations:** `M5-llm-baseline-100`, `M5-llm-baseline-1000`, `M5-llm-baseline-5000`
  (raw rows in the prompt).
- **How to run** (PowerShell quoting):
  ```powershell
  python scripts/run_linear.py --repeats 5 --label M5-llm-baseline-100 --set "pipeline.nodes=[context,llm_baseline,evaluator]" --set "context.sections=[samples]" --set "context.sample_rows=100"
  python scripts/run_linear.py --repeats 5 --label M5-llm-baseline-1000 --set "pipeline.nodes=[context,llm_baseline,evaluator]" --set "context.sections=[samples]" --set "context.sample_rows=1000"
  python scripts/run_linear.py --repeats 5 --label M5-llm-baseline-5000 --set "pipeline.nodes=[context,llm_baseline,evaluator]" --set "context.sections=[samples]" --set "context.sample_rows=5000"
  ```
  Or in the UI: Run tab → "Pure LLM baseline", set sample rows.
- **Repeats:** 5. Expected spend (cache-free): ≈ $0.016 / ~$0.1 / ≈ $0.43 per run
  (100 / 1000 / 5000 rows; ≈ 43 input tokens per Adult row) → ≈ $3 total.
- **Commit:** `a0b2720` (clean `main`)
- **Results:**
  | config | runs ok | rf F1 | logreg F1 | input tok | output tok | cost 1st run | cost cache-free | latency |
  |---|---|---|---|---|---|---|---|---|
  | M5-llm-baseline-100 | 5/7 | 0.6965 ± 0.0000 | 0.6413 ± 0.0000 (not conv.) | 4,609 | 481 | $0.0164 | $0.0140 | 15.5 s |
  | M5-llm-baseline-1000 | 5/6 | 0.6972 ± 0.0017 | 0.6404 ± 0.0011 (not conv.) | 43,132 | 498 | $0.1128 | $0.0912 | 16.3 s |
  | M5-llm-baseline-5000 | 5/5 | 0.7002 ± 0.0027 | 0.6442 ± 0.0087 | 214,071 | 535 | $0.5404 | $0.4335 | 17.3 s |

  Same setup (`a0b2720`). The 3 failed runs are network errors (`OpenAIConnectionError`
  before any token), not code failures; re-run under the same labels (no generated
  code failed in any run). rf below the floor (0.7011) at every row count; logreg
  ≈ 0.02 below the agent. Cost grows linearly with rows: 5000 rows ≈ 60× the agent
  (cache-free $0.43 vs $0.0071) for lower F1 on both evaluators.
- **Notes:** smoke 2026-12-06 (dirty tree, 100 rows): rf 0.6965 / logreg 0.6413 (not
  converged), 4,609 in / 487 out tokens, $0.0164. 5000 rows ≈ 214k input tokens, below
  the 272k long-context price tier. Executes LLM-written code locally (subprocess, not a
  sandbox). Replaces the old `baseline/` folder (Titanic-sample naive baselines),
  deleted 2026-12-07.

### M6 — Planner without rationale (output-token trimming)
- **Status:** pending
- **Added:** 2026-12-07 — **Roadmap:** Phase 2 item 16b
- **What changes:** the planner is asked not to write the per-step `rationale` (it is
  optional in `plan.PlanStep`, default `""`, and the executor never reads it). Planned
  as a versioned prompt variant selected from config, e.g.
  `planner.system_prompt=planner_system_norationale_v1.md` (same text as v1 minus the
  rationale in the output format), so the run log records which prompt ran. Content
  of the plan (ops, columns, params) should be unaffected.
- **Why:** output is 5× the input price (gpt-6.2-sol $10 vs $2 per Mtok) and is the
  larger part of a planner call's cost: Telco full test (2026-12-07, `d926c4c`)
  346–591 output vs 875–1,916 input tokens; output ≈ 50–80 % of the cache-free $ per
  run. Expected −30…50 % output tokens.
- **Measure:** output (and reasoning) tokens, $ per run, latency; rf + logreg F1;
  plan shape (n steps, ops used) — check the plan itself doesn't get worse or shorter
  in content when the model stops explaining itself.
- **Compare against:** the same context rung with rationale (M1-full, M3-stats).
- **Configurations:** {M1-full, M3-stats} × {rationale on, off}, Adult (+ Telco).
- **How to run:** *(once the prompt variant exists)*
  `python scripts/run_linear.py --repeats 5 --label M6-stats-norationale --set "context.sections=[schema,target,stats]" --set "planner.system_prompt=planner_system_norationale_v1.md"`
- **Repeats:** 5
- **Commit:** –
- **Results:** –
- **Notes:** reasoning tokens are billed as output too and are not affected by this; if
  reasoning dominates, the saving is smaller. When `ready`: decide whether it joins
  `full_test`.

## Ideas backlog

Cost-saving or measurable-technique ideas noted while working — not yet planned as a
measurement point or scheduled on the roadmap. Promote one to an `M<n>` entry when
it's picked up.

- **Prompt-cache-friendly prompt order** (2026-11-28, likely Phase 3). OpenAI bills a
  repeated prompt *prefix* at a discount (cached input tokens) once it is ≥ 1,024
  tokens and identical between calls. Today the order is system prompt → task →
  dataset context (varies per run) → op list (always the same), so the static op list
  sits after the variable part and can never be cached. Moving the op list (and other
  static text) into the system prompt makes the static prefix longer and may cross the
  1,024-token threshold. Matters for repeats and especially the Phase 3 retry loop,
  where the same prefix is sent again. Measure: `cached_input_tokens` and $ per call,
  prompt order as a config/prompt-version switch, same content.
- **Reasoning effort as a cost knob** (2026-11-28). GPT-6 models spend hidden
  reasoning tokens billed as output; `models.<tier>.reasoning_effort`
  (none|low|medium|high|xhigh|max) exists in config, default `low`. A ladder
  low → medium → high on the planner gives a cost–F1 curve of its own. At `low` the
  Adult planner used 0 reasoning tokens in the first smoke run.
- **Cache-free vs cache-warm cost** (2026-11-28). Repeats share an identical prompt
  and hit OpenAI's prompt cache; decide how the thesis reports cost (cold, warm, or
  both) — a small analysis helper can re-price any run from its logged tokens.
