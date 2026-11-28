from __future__ import annotations

import pandas as pd

from agentprep.evaluation import score_all
from agentprep.runtime import RunContext
from agentprep.state import RunState


def evaluator_node(state: RunState, ctx: RunContext) -> RunState:
    ref = state.get("processed_ref")
    if ref:
        df = pd.read_parquet(ref)
    else:
        ctx.logger.log_event("evaluator", "fallback", reason="no processed data; scoring raw data")
        df = ctx.raw_data()
    by_evaluator = score_all(df, ctx.config)
    return {"scores": by_evaluator[ctx.config.evaluation.primary], "scores_by_evaluator": by_evaluator}
