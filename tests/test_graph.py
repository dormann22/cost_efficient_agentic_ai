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
    assert record["totals"]["cost_usd"] > 0  # priced via config, keyed by gpt-4o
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
