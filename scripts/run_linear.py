"""Run the linear graph (context -> planner -> executor -> evaluator) N times.

Every run writes logs/runs/<run_id>/ (run.json, calls.jsonl, events.jsonl, processed
data) and appends to logs/runs.jsonl. Any config value can be overridden per run, so
ablations need no config edits:

    python scripts/run_linear.py --repeats 5 --label M1-full
    python scripts/run_linear.py --repeats 1 --label M1-no-planner --set "pipeline.nodes=[context,executor,evaluator]"
    python scripts/run_linear.py --label M1-schema-only --set "context.sections=[schema,target]"
"""

from __future__ import annotations

import argparse
import statistics

from dotenv import load_dotenv

from agentprep.config import DEFAULT_CONFIG_PATH, load_config
from agentprep.graph import run_pipeline


def _mean_std(values: list[float]) -> str:
    if not values:
        return "n/a"
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.4f} +/- {std:.4f}"


def _secondary(record: dict) -> str:
    """Non-primary evaluator F1s for the per-run line, e.g. ' logreg_f1=0.61'."""
    parts = []
    for name, scores in (record.get("scores_by_evaluator") or {}).items():
        if name != record["primary_evaluator"]:
            flag = "" if scores.get("converged", True) else "(not converged)"
            parts.append(f" {name}_f1={round(scores['f1'], 4)}{flag}")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--label", default=None, help="name for this configuration, e.g. M1-full")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args()

    load_dotenv()
    config = load_config(args.config, args.overrides)
    print(f"nodes={config.pipeline.nodes} config_hash={config.config_hash()} label={args.label}")

    records = []
    for i in range(1, args.repeats + 1):
        record = run_pipeline(config, label=args.label)
        records.append(record)
        totals = record["totals"]
        f1 = (record["scores"] or {}).get("f1")
        print(
            f"[{i}/{args.repeats}] {record['run_id']} {record['status']}"
            f" f1={f1 if f1 is None else round(f1, 4)}"
            f" tokens in/cached/out(reasoning)={totals['input_tokens']}/{totals['cached_input_tokens']}"
            f"/{totals['output_tokens']}({totals['reasoning_tokens']})"
            f" cost=${totals['cost_usd']:.4f} steps={record['plan_n_steps']}"
            + _secondary(record)
            + (f"\n    error in {record['failed_node']}: {record['error']}" if record["error"] else "")
        )

    ok = [r for r in records if r["status"] == "ok"]
    print(f"\n{len(ok)}/{len(records)} runs ok")
    print(f"f1 ({config.evaluation.primary}, primary): {_mean_std([r['scores']['f1'] for r in ok])}")
    for name in config.evaluation.evaluators:
        if name != config.evaluation.primary:
            print(f"f1 ({name}): {_mean_std([r['scores_by_evaluator'][name]['f1'] for r in ok])}")
    print(f"cost: {_mean_std([r['totals']['cost_usd'] for r in records])} USD per run")
    if records and records[0]["git_dirty"]:
        print("WARNING: working tree was dirty; commit before measuring for MEASUREMENTS.md")


if __name__ == "__main__":
    main()
