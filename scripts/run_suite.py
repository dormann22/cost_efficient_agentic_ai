"""Run a test suite (suites/<name>.yaml): every configuration it lists, on one dataset.

    python scripts/run_suite.py --suite full_test
    python scripts/run_suite.py --suite full_test --set data.active=telco
    python scripts/run_suite.py --suite full_test --dry-run      # what would run, no calls

Each run is a normal pipeline run (same logs as scripts/run_linear.py), labelled with
the configuration's label; run.json records the suite name and version. Configurations
whose dataset placeholder is missing (e.g. no handmade reference) are skipped and
listed. Progress lines `[k/N] <run_id> ok|failed ...` count across the whole suite.
"""

from __future__ import annotations

import argparse
import statistics

from dotenv import load_dotenv

from agentprep.config import DEFAULT_CONFIG_PATH, load_config
from agentprep.graph import run_pipeline
from agentprep.suites import load_suite, resolve


def _fmt(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"{statistics.mean(values):.4f} +/- {statistics.stdev(values) if len(values) > 1 else 0.0:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="full_test")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="base overrides for every configuration, e.g. data.active=telco")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    base = load_config(args.config, args.overrides)
    suite = load_suite(base, args.suite)
    entries = resolve(suite, base)
    todo = [e for e in entries if not e.skipped]
    total = sum(e.repeats for e in todo)
    print(f"suite={suite.name} v{suite.version} dataset={base.data.active} configurations={len(todo)} runs={total}")
    for e in entries:
        print(f"  {'SKIP' if e.skipped else 'run '} {e.label:24s} x{e.repeats}" + (f"  ({e.skipped})" if e.skipped else ""))
    if args.dry_run:
        return

    tag = {"name": suite.name, "version": suite.version}
    done, summary = 0, []
    for i, entry in enumerate(todo, start=1):
        config = load_config(args.config, args.overrides + entry.override_args())
        print(f"\n== [{i}/{len(todo)}] {entry.label} x{entry.repeats} ==")
        records = []
        for _ in range(entry.repeats):
            done += 1
            record = run_pipeline(config, label=entry.label, suite=tag)
            records.append(record)
            t, f1 = record["totals"], (record["scores"] or {}).get("f1")
            print(f"[{done}/{total}] {record['run_id']} {record['status']}"
                  f" f1={f1 if f1 is None else round(f1, 4)} in={t['input_tokens']} out={t['output_tokens']}"
                  f" cost=${t['cost_usd']:.4f}" + (f"\n    error in {record['failed_node']}: {record['error']}" if record["error"] else ""))
        ok = [r for r in records if r["status"] == "ok"]
        summary.append((entry.label, len(ok), len(records),
                        {n: [r["scores_by_evaluator"][n]["f1"] for r in ok] for n in config.evaluation.evaluators},
                        [r["totals"]["cost_usd"] for r in records]))

    print(f"\n== summary: {suite.name} v{suite.version} on {base.data.active} ==")
    for label, n_ok, n, f1s, costs in summary:
        scores = "  ".join(f"{name} {_fmt(v)}" for name, v in f1s.items())
        print(f"{label:24s} {n_ok}/{n} ok  {scores}  cost {_fmt(costs)}")
    if records and records[0]["git_dirty"]:
        print("WARNING: working tree was dirty; commit before measuring for MEASUREMENTS.md")


if __name__ == "__main__":
    main()
