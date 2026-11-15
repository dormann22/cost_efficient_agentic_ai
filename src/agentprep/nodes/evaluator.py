from __future__ import annotations

import pandas as pd

from agentprep.evaluation import train_and_score
from agentprep.runtime import RunContext
from agentprep.state import RunState


def evaluator_node(state: RunState, ctx: RunContext) -> RunState:
    ref = state.get("processed_ref")
    if ref:
        df = pd.read_parquet(ref)
    else:
        ctx.logger.log_event("evaluator", "fallback", reason="no processed data; scoring raw data")
        df = ctx.raw_data()
    return {"scores": train_and_score(df, ctx.config)}
