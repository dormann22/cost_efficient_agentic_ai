from __future__ import annotations

import csv
import io
import json

import pandas as pd

from agentprep.config import ContextCfg, DatasetCfg
from agentprep.runtime import RunContext
from agentprep.state import RunState


def build_context(
    df: pd.DataFrame,
    train_index: list[int],
    dataset_cfg: DatasetCfg,
    context_cfg: ContextCfg,
    seed: int,
) -> dict:
    """What the planner gets to see, built from TRAIN rows only.

    Phase 1 stand-in for the metadata profiler: schema, target labels and k raw sample
    rows, each section switchable via `context.sections`.
    """
    train = df.loc[train_index]
    context: dict = {}
    if "schema" in context_cfg.sections:
        # Row count is schema-level metadata: without `schema` (e.g. the llm_baseline's
        # samples-only context) nothing but the sampled rows reaches the prompt.
        context["n_train_rows"] = len(train)
        context["columns"] = [{"name": c, "dtype": str(train[c].dtype)} for c in train.columns]
    if "target" in context_cfg.sections:
        labels = train[dataset_cfg.target_column].dropna().unique()
        context["target"] = {
            "column": dataset_cfg.target_column,
            "classes": sorted(str(v) for v in labels),
        }
    if "samples" in context_cfg.sections and context_cfg.sample_rows > 0:
        sample = train.sample(n=min(context_cfg.sample_rows, len(train)), random_state=seed)
        context["sample_rows"] = json.loads(sample.to_json(orient="records"))
    return context


def format_context(context: dict, fmt: str = "text") -> str:
    """Serialize the context for the planner prompt. Same content in every format;
    only the token cost differs (measurement point M2).

    - text (default since 2026-11-28): one line per column, sample rows as CSV
      (~63 % fewer tokens than json_pretty on Adult).
    - json_compact: JSON without whitespace.
    - json_pretty: indented JSON (the format used until 2026-11-28).
    """
    if fmt == "json_pretty":
        return json.dumps(context, indent=2, ensure_ascii=False)
    if fmt == "json_compact":
        return json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    if fmt != "text":
        raise ValueError(f"unknown context format {fmt!r}")

    lines = [f"n_train_rows: {context['n_train_rows']}"] if "n_train_rows" in context else []
    if "target" in context:
        # repr keeps leading/trailing spaces in labels visible (e.g. ' >50K')
        lines.append(f"target: {context['target']['column']}, classes {context['target']['classes']}")
    if "columns" in context:
        lines.append("columns (name: dtype):")
        lines += [f"  {c['name']}: {c['dtype']}" for c in context["columns"]]
    rows = context.get("sample_rows")
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        lines.append(f"sample rows ({len(rows)}, CSV; missing = empty field):")
        lines.append(buf.getvalue().rstrip("\n"))
    return "\n".join(lines)


def context_node(state: RunState, ctx: RunContext) -> RunState:
    cfg = ctx.config
    context = build_context(
        ctx.raw_data(), ctx.split().train_index, cfg.active_dataset(), cfg.context, cfg.project.seed
    )
    return {"context": context}
