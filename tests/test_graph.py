import json

import pytest
from conftest import TOY_PLAN, fake_llm

from agentprep.graph import run_pipeline
from agentprep.llm import BudgetExceeded
from agentprep.nodes import context_node
from agentprep.nodes.context import format_context
from agentprep.nodes.planner import NO_CONTEXT
from agentprep.plan import Plan
from agentprep.runtime import RunContext


def _calls(record, config):
    path = config.path("logs") / "runs" / record["run_id"] / "calls.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _with(config, **sections):
    return config.model_copy(update=sections, deep=True)


def test_full_linear_run_scores_and_logs_cost(toy_config):
    record = run_pipeline(toy_config, label="t", chat_models=fake_llm(json.dumps(TOY_PLAN)))

    assert record["status"] == "ok", record["error"]
    assert record["plan_source"] == "planner"
    assert 0 <= record["scores"]["f1"] <= 1
    assert record["totals"]["input_tokens"] == 1000
    assert record["totals"]["cost_usd"] > 0  # priced via config, keyed by the big model name
    assert record["split_hash"] and record["config_hash"]
    assert set(record["scores_by_evaluator"]) == set(toy_config.evaluation.evaluators)
    assert record["scores"] == record["scores_by_evaluator"][record["primary_evaluator"]]
    assert record["evaluator_versions"]["rf"] == "rf-v1"
    assert set(record["node_latency_s"]) == {"context", "planner", "executor", "evaluator"}

    (call,) = _calls(record, toy_config)
    assert call["node"] == "planner" and call["success"]
    assert call["prompt_files"] == ["planner_system_v1.md", "planner_user_v1.md"]
    assert (toy_config.path("logs") / "runs.jsonl").exists()


def test_without_planner_uses_fixed_plan_and_no_llm(toy_config):
    config = _with(toy_config, pipeline=toy_config.pipeline.model_copy(
        update={"nodes": ["context", "executor", "evaluator"]}))
    record = run_pipeline(config)

    assert record["status"] == "ok", record["error"]
    assert record["plan_source"] == "fixed"
    assert record["totals"]["llm_calls"] == 0
    assert [f["node"] for f in record["fallbacks"]] == ["executor"]


def test_without_context_planner_is_told_so(toy_config):
    config = _with(toy_config, pipeline=toy_config.pipeline.model_copy(
        update={"nodes": ["planner", "executor", "evaluator"]}))
    record = run_pipeline(config, chat_models=fake_llm(json.dumps(TOY_PLAN)))

    assert record["status"] == "ok", record["error"]
    assert NO_CONTEXT in _calls(record, config)[0]["prompt"]["user"]


def test_invalid_planner_json_fails_run_at_planner(toy_config):
    record = run_pipeline(toy_config, chat_models=fake_llm("not json"))

    assert record["status"] == "failed"
    assert record["failed_node"] == "planner"
    assert record["scores"] is None
    assert record["totals"]["llm_calls"] == 1  # failed call is still logged and costed


def test_bad_plan_fails_run_at_executor(toy_config):
    bad = {"steps": [{"op": "drop", "columns": ["no_such_column"]}]}
    record = run_pipeline(toy_config, chat_models=fake_llm(json.dumps(bad)))

    assert record["status"] == "failed"
    assert record["failed_node"] == "executor"


def test_incomplete_plan_fails_at_evaluator(toy_config):
    record = run_pipeline(toy_config, chat_models=fake_llm(json.dumps({"steps": []})))

    assert record["failed_node"] == "evaluator"
    assert "non-numeric" in record["error"]


def test_context_node_is_callable_alone_and_samples_train_only(toy_config):
    ctx = RunContext.create(toy_config)
    update = context_node({}, ctx)

    train_ids = set(ctx.split().train_index)
    assert {row["id"] for row in update["context"]["sample_rows"]} <= train_ids
    assert update["context"]["n_train_rows"] == len(train_ids)
    assert update["context"]["target"]["classes"] == ["no", "yes"]


def test_context_sections_are_switchable(toy_config):
    config = _with(toy_config, context=toy_config.context.model_copy(update={"sections": ["schema"]}))
    context = context_node({}, RunContext.create(config))["context"]
    assert "columns" in context and "sample_rows" not in context and "target" not in context


def test_budget_stops_further_calls(toy_config):
    config = _with(toy_config, budget=toy_config.budget.model_copy(update={"max_usd_per_run": 1e-9}))
    ctx = RunContext.create(config, chat_models=fake_llm(json.dumps(TOY_PLAN), json.dumps(TOY_PLAN)))
    kwargs = dict(tier="big", node="planner", subtask="plan", system="s", user="u", schema=Plan)

    ctx.llm.call_json(**kwargs)
    with pytest.raises(BudgetExceeded):
        ctx.llm.call_json(**kwargs)


CONTEXT = {
    "n_train_rows": 3,
    "columns": [{"name": "age", "dtype": "float64"}, {"name": "color", "dtype": "str"}],
    "target": {"column": "label", "classes": [" no", " yes"]},
    "sample_rows": [{"age": 30.0, "color": " red"}, {"age": None, "color": " ?"}],
}


def test_text_format_is_one_line_per_column_with_csv_rows():
    text = format_context(CONTEXT, "text")
    lines = text.splitlines()
    assert "  age: float64" in lines and "  color: str" in lines
    assert "target: label, classes [' no', ' yes']" in lines  # label spaces stay visible
    assert lines[-3:] == ["age,color", "30.0, red", ", ?"]  # None -> empty field, spaces kept


def test_json_formats_carry_the_same_content():
    assert json.loads(format_context(CONTEXT, "json_pretty")) == CONTEXT
    assert json.loads(format_context(CONTEXT, "json_compact")) == CONTEXT
    assert len(format_context(CONTEXT, "json_compact")) < len(format_context(CONTEXT, "json_pretty"))
    with pytest.raises(ValueError):
        format_context(CONTEXT, "yaml")


@pytest.mark.parametrize("fmt", ["text", "json_compact", "json_pretty"])
def test_context_format_reaches_prompt_and_run_record(toy_config, fmt):
    config = _with(toy_config, context=toy_config.context.model_copy(update={"format": fmt}))
    record = run_pipeline(config, chat_models=fake_llm(json.dumps(TOY_PLAN)))

    assert record["status"] == "ok", record["error"]
    assert record["context_format"] == fmt
    user_prompt = _calls(record, config)[0]["prompt"]["user"]
    assert ("  age: " in user_prompt) == (fmt == "text")


def test_cost_accounts_for_cache_reads_writes_and_reasoning(toy_config):
    """input includes cached + cache-written tokens; output includes reasoning tokens."""
    record = run_pipeline(toy_config, chat_models=fake_llm(
        json.dumps(TOY_PLAN), input_tokens=1_000_000, cached=200_000, cache_write=300_000,
        output_tokens=100_000, reasoning=60_000))

    price = toy_config.cost.pricing[toy_config.models.big.name]
    expected = (0.5 * price.input_per_mtok + 0.2 * price.cached_input_per_mtok
                + 0.3 * price.cache_write_per_mtok + 0.1 * price.output_per_mtok)
    call = _calls(record, toy_config)[0]
    assert call["cost_usd"] == pytest.approx(expected)
    assert call["reasoning_tokens"] == 60_000 and call["cache_write_input_tokens"] == 300_000
    assert call["reasoning_effort"] == toy_config.models.big.reasoning_effort
    assert record["totals"]["reasoning_tokens"] == 60_000


def test_unset_temperature_is_not_sent_and_reasoning_effort_is(toy_config, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")  # only builds the client, no call
    from agentprep.config import ModelCfg
    from agentprep.llm.client import _build_chat_model

    model = _build_chat_model(ModelCfg(provider="openai", name="gpt-6.2-sol", reasoning_effort="low"))
    assert model.temperature is None and model.reasoning_effort == "low"
    model = _build_chat_model(ModelCfg(provider="openai", name="gpt-4o", temperature=0.0))
    assert model.temperature == 0.0 and model.reasoning_effort is None


def test_run_logs_do_not_mark_the_tree_dirty():
    from agentprep.config import REPO_ROOT
    from agentprep.run_log import git_state

    logs = REPO_ROOT / "logs"
    with_logs_ignored = git_state(ignore=[logs])["git_dirty"]
    plain = git_state()["git_dirty"]
    # ignoring can only make the tree cleaner, never dirtier
    assert not (with_logs_ignored and not plain)


def test_stats_section_is_metadata_only_and_train_only(toy_config):
    from agentprep.nodes.context import build_context

    config = _with(toy_config, context=toy_config.context.model_copy(update={"sections": ["stats"]}))
    ctx = RunContext.create(config)
    context = context_node({}, ctx)["context"]
    assert set(context) == {"n_train_rows", "stats"}  # no schema, no sample rows

    cols = context["stats"]["columns"]
    assert "label" not in cols  # the target is summarized as its class balance only
    assert cols["age"]["missing_pct"] > 0 and {"min", "max", "mean", "std", "skew"} <= set(cols["age"])
    assert cols["color"]["sentinels"] == {"?": pytest.approx(cols["color"]["top"]["?"])}
    assert cols["color"]["whitespace"] is True and "min" not in cols["color"]
    assert sum(context["stats"]["target_balance"].values()) == pytest.approx(100, abs=0.2)

    # Train rows only: stats change when computed on all rows instead.
    df, split = ctx.raw_data(), ctx.split()
    everything = build_context(df, list(df.index), config.active_dataset(), config.context, 42)
    assert everything["n_train_rows"] == len(df) != context["n_train_rows"] == len(split.train_index)


def test_stats_text_format_merges_dtype_and_statistics(toy_config):
    config = _with(toy_config, context=toy_config.context.model_copy(update={"sections": ["schema", "target", "stats"]}))
    text = format_context(context_node({}, RunContext.create(config))["context"], "text")

    assert "columns (name: dtype | statistics):" in text
    assert "balance 'no'" in text or "balance 'yes'" in text
    color = next(line for line in text.splitlines() if line.strip().startswith("color:"))
    assert "sentinel '?'" in color and "stray whitespace" in color and "top " in color
    id_line = next(line for line in text.splitlines() if line.strip().startswith("id:"))
    assert "missing" not in id_line and "unique 60, range 0.." in id_line  # 60 train rows of 80


def test_numbers_stored_as_text_are_flagged():
    import pandas as pd
    from agentprep.nodes.context import column_stats

    st = column_stats(pd.Series(["1.5", "2", " ", "3.25"] * 5))
    assert st["numeric_like_pct"] == 75.0 and st["sentinels"] == {"": 25.0}


def test_stats_are_plain_python_for_the_checkpointer():
    """Numbers stored as text (e.g. Telco's TotalCharges with blanks) add numeric_like_pct;
    every stat must survive the checkpointer's serializer (numpy scalars don't)."""
    import pandas as pd
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    from agentprep.nodes.context import column_stats

    s = pd.Series(["29.85", "1889.5", " ", "108.15", "1840.75"] * 10, dtype=object)
    stats = column_stats(s)
    assert stats["numeric_like_pct"] == 80.0 and type(stats["numeric_like_pct"]) is float
    JsonPlusSerializer().dumps_typed({"context": {"stats": {"columns": {"x": stats}}}})


def test_error_outside_any_node_is_a_logged_failed_run(toy_config, monkeypatch):
    def broken_checkpointer(config):
        raise TypeError("Type is not msgpack serializable: numpy.float64")

    monkeypatch.setattr("agentprep.graph.make_checkpointer", broken_checkpointer)
    record = run_pipeline(toy_config, label="graph-error")
    assert record["status"] == "failed" and record["failed_node"] == "graph"
    assert "msgpack" in record["error"]
    assert (toy_config.path("logs") / "runs" / record["run_id"] / "run.json").exists()
