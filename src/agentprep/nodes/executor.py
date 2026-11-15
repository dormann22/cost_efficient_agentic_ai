from __future__ import annotations

import pandas as pd
from pydantic import ValidationError

from agentprep.ops import OPS, PlanError
from agentprep.plan import Plan, load_plan
from agentprep.runtime import RunContext
from agentprep.state import RunState


def execute_plan(
    df: pd.DataFrame,
    plan: Plan,
    train_index: list[int],
    target_column: str,
    enabled_ops: list[str],
) -> pd.DataFrame:
    """Run the plan step by step. Each op is fit on the train rows of the current frame
    and applied to all rows. Raises PlanError on anything the plan gets wrong.
    """
    target = df[target_column].copy()
    for i, step in enumerate(plan.steps, start=1):
        where = f"step {i} ({step.op})"
        if step.op not in OPS:
            raise PlanError(f"{where}: unknown op {step.op!r}")
        if step.op not in enabled_ops:
            raise PlanError(f"{where}: op {step.op!r} is disabled in this run")
        if not step.columns:
            raise PlanError(f"{where}: no columns given")
        if target_column in step.columns:
            raise PlanError(f"{where}: ops must not touch the target column {target_column!r}")
        missing = [c for c in step.columns if c not in df.columns]
        if missing:
            raise PlanError(f"{where}: column(s) {missing} don't exist at this point")

        spec = OPS[step.op]
        try:
            params = spec.params.model_validate(step.params)
        except ValidationError as exc:
            raise PlanError(f"{where}: invalid params: {exc}") from exc

        try:
            transform = spec.fit(df.loc[train_index], step.columns, params)
            df = transform(df)
        except PlanError as exc:
            raise PlanError(f"{where}: {exc}") from exc

        if not df.index.equals(target.index) or not df[target_column].equals(target):
            raise PlanError(f"{where}: changed rows or the target column")
    return df


def executor_node(state: RunState, ctx: RunContext) -> RunState:
    cfg = ctx.config
    update: RunState = {}
    if state.get("plan") is not None:
        plan = Plan.model_validate(state["plan"])
    else:
        if not cfg.pipeline.fixed_plan:
            raise PlanError("no plan: planner disabled and pipeline.fixed_plan is not set")
        path = cfg.path("plans") / cfg.pipeline.fixed_plan
        plan = load_plan(path)
        ctx.logger.log_event("executor", "fallback", reason="no planner plan; using fixed plan", fixed_plan=str(path))
        update = {"plan": plan.model_dump(), "plan_source": "fixed"}

    processed = execute_plan(
        ctx.raw_data(),
        plan,
        ctx.split().train_index,
        cfg.active_dataset().target_column,
        cfg.ops.enabled if cfg.ops else list(OPS),
    )
    path = ctx.logger.artifact_path("processed.parquet")
    processed.to_parquet(path)
    return {**update, "processed_ref": str(path)}
