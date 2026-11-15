from __future__ import annotations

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
    context: dict = {"n_train_rows": len(train)}
    if "schema" in context_cfg.sections:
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


def context_node(state: RunState, ctx: RunContext) -> RunState:
    cfg = ctx.config
    context = build_context(
        ctx.raw_data(), ctx.split().train_index, cfg.active_dataset(), cfg.context, cfg.project.seed
    )
    return {"context": context}
