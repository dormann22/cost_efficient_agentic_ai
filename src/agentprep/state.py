from __future__ import annotations

from typing import TypedDict


class RunState(TypedDict, total=False):
    """State passed between graph nodes. JSON-serializable only (checkpointed):
    data lives on disk and is referenced by path, never stored as a DataFrame.
    """

    run_id: str
    dataset: str
    split_hash: str
    context: dict          # what the planner is shown (context node, later profiler)
    plan: dict             # Plan.model_dump()
    plan_source: str       # "planner" | "fixed" | "llm_baseline"
    generated_code: str    # llm_baseline only: the Python source the model wrote
    processed_ref: str     # path to the processed data (parquet)
    scores: dict           # primary evaluator's scores (evaluation.primary)
    scores_by_evaluator: dict  # {evaluator name: scores} for every enabled evaluator
    error: str             # set by the first node that fails; later nodes don't run
    failed_node: str
