from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agentprep.config import NODE_ORDER, Config
from agentprep.nodes import NODES
from agentprep.runtime import RunContext
from agentprep.state import RunState


def _wrap(name: str, ctx: RunContext):
    """Bind ctx, time the node, and turn an exception into `error` in the state so the
    run ends cleanly with the failure logged (a failed plan is a result, not a crash).
    """
    node = NODES[name]

    def run(state: RunState) -> RunState:
        ctx.logger.log_event(name, "node_start")
        start = time.perf_counter()
        try:
            update = node(state, ctx)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            ctx.logger.log_event(name, "node_error", latency_s=time.perf_counter() - start, error=error)
            # A node may attach what it produced before failing (e.g. llm_baseline's code).
            return {**getattr(exc, "state_update", {}), "error": error, "failed_node": name}
        ctx.logger.log_event(name, "node_done", latency_s=time.perf_counter() - start)
        return update

    return run


def _continue_unless_failed(next_node: str):
    return lambda state: END if state.get("error") else next_node


def build_graph(ctx: RunContext, checkpointer: BaseCheckpointSaver | None = None):
    """Linear graph over the nodes enabled in `pipeline.nodes`, in canonical order.

    A disabled node is simply absent; the next node handles the gap with a logged
    fallback (see the nodes). A failing node ends the run.
    """
    enabled = [n for n in NODE_ORDER if n in ctx.config.pipeline.nodes]
    if not enabled:
        raise ValueError("pipeline.nodes is empty")

    builder = StateGraph(RunState)
    for name in enabled:
        builder.add_node(name, _wrap(name, ctx))
    builder.add_edge(START, enabled[0])
    for current, following in zip(enabled, enabled[1:]):
        builder.add_conditional_edges(current, _continue_unless_failed(following), [following, END])
    builder.add_edge(enabled[-1], END)
    return builder.compile(checkpointer=checkpointer)


@contextmanager
def make_checkpointer(config: Config) -> Iterator[BaseCheckpointSaver | None]:
    kind = config.pipeline.checkpointer
    if kind == "none":
        yield None
    elif kind == "memory":
        yield InMemorySaver()
    else:
        path = config.path("logs") / "checkpoints.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        try:
            yield SqliteSaver(conn)
        finally:
            conn.close()


def run_pipeline(
    config: Config,
    label: str | None = None,
    chat_models: dict[str, BaseChatModel] | None = None,
    suite: dict | None = None,
) -> dict:
    """One full run: build the graph from config, invoke it, write the run record.

    The checkpoint thread id is the run id, so a run can be inspected (or resumed)
    with `graph.get_state({"configurable": {"thread_id": run_id}})`.
    """
    ctx = RunContext.create(config, label=label, chat_models=chat_models, suite=suite)
    split_hash = ctx.split().split_hash()
    initial: RunState = {
        "run_id": ctx.logger.run_id,
        "dataset": config.data.active,
        "split_hash": split_hash,
    }
    try:
        with make_checkpointer(config) as checkpointer:
            graph = build_graph(ctx, checkpointer)
            final = graph.invoke(initial, {"configurable": {"thread_id": ctx.logger.run_id}})
    except Exception as exc:  # outside any node (e.g. checkpointing): still a logged, failed run
        error = f"{type(exc).__name__}: {exc}"
        ctx.logger.log_event("graph", "graph_error", error=error)
        final = {**initial, "error": error, "failed_node": "graph"}
    return ctx.logger.finish(final, split_hash)
