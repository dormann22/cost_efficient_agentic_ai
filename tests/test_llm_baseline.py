import json

import pytest
from conftest import fake_llm
from pydantic import ValidationError

from agentprep.config import load_config
from agentprep.graph import run_pipeline
from agentprep.nodes.llm_baseline import BaselineCodeError, extract_code, run_generated_code
from agentprep.runtime import RunContext

GOOD_CODE = '''
import pandas as pd

def fit(train_df):
    return {"age": train_df["age"].median(), "colors": sorted(train_df["color"].str.strip().unique())}

def transform(state, df):
    out = pd.DataFrame(index=df.index)
    out["age"] = df["age"].fillna(state["age"])
    color = df["color"].str.strip()
    for c in state["colors"]:
        out["color_" + c] = (color == c).astype(int)
    out["label"] = df["label"]
    return out
'''

RAISES = "def fit(train_df):\n    raise ValueError('boom')\n\ndef transform(state, df):\n    return df\n"
DROPS_ROWS = GOOD_CODE + "\n_t = transform\ndef transform(state, df):\n    return _t(state, df).iloc[:-1]\n"
CHANGES_TARGET = GOOD_CODE + "\n_t = transform\ndef transform(state, df):\n    o = _t(state, df)\n    o['label'] = 1\n    return o\n"
SLEEPS = "import time\ndef fit(train_df):\n    time.sleep(60)\n\ndef transform(state, df):\n    return df\n"
# Fits on whatever rows it is given; the harness must hand it train rows only.
RECORDS_FIT_ROWS = '''
import json
def fit(train_df):
    open("fit_rows.json", "w").write(json.dumps(sorted(int(i) for i in train_df.index)))
    return None

def transform(state, df):
    return df
'''


def _baseline_config(config, **overrides):
    pipeline = config.pipeline.model_copy(update={"nodes": ["context", "llm_baseline", "evaluator"]})
    context = config.context.model_copy(update={"sections": ["samples"], "sample_rows": 10})
    cfg = config.model_copy(update={"pipeline": pipeline, "context": context}, deep=True)
    if overrides:
        cfg = cfg.model_copy(update={"llm_baseline": cfg.llm_baseline.model_copy(update=overrides)})
    return cfg


def _calls(record, config):
    path = config.path("logs") / "runs" / record["run_id"] / "calls.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _harness(toy_config, code, tmp_path, timeout_s=60):
    ctx = RunContext.create(toy_config)
    return run_generated_code(code, ctx.raw_data(), ctx.split().train_index, "label", tmp_path / "w", timeout_s)


def test_baseline_run_scores_logs_and_records_code(toy_config):
    config = _baseline_config(toy_config)
    record = run_pipeline(config, label="b", chat_models=fake_llm(json.dumps({"code": GOOD_CODE})))

    assert record["status"] == "ok", record["error"]
    assert record["plan_source"] == "llm_baseline"
    assert record["generated_code"] == GOOD_CODE
    assert 0 <= record["scores"]["f1"] <= 1
    assert record["totals"]["llm_calls"] == 1 and record["totals"]["cost_usd"] > 0
    assert set(record["node_latency_s"]) == {"context", "llm_baseline", "evaluator"}
    (call,) = _calls(record, config)
    assert call["node"] == "llm_baseline" and call["prompt_files"] == [
        "llm_baseline_system_v1.md", "llm_baseline_user_v1.md"]


def test_baseline_prompt_carries_raw_rows_and_nothing_else(toy_config):
    config = _baseline_config(toy_config)
    record = run_pipeline(config, chat_models=fake_llm(json.dumps({"code": GOOD_CODE})))
    user = _calls(record, config)[0]["prompt"]["user"]

    assert "Target column: label" in user
    assert "sample rows (10, CSV" in user
    assert "n_train_rows" not in user and "columns (name: dtype)" not in user and "classes" not in user


def test_failing_code_fails_the_run_and_keeps_the_code(toy_config):
    config = _baseline_config(toy_config)
    record = run_pipeline(config, chat_models=fake_llm(json.dumps({"code": RAISES})))

    assert record["status"] == "failed" and record["failed_node"] == "llm_baseline"
    assert "boom" in record["error"]
    assert record["generated_code"] == RAISES
    assert record["totals"]["llm_calls"] == 1  # the call is still logged and costed


@pytest.mark.parametrize("code, message", [(DROPS_ROWS, "changed the rows"), (CHANGES_TARGET, "changed the target")])
def test_output_contract_is_enforced(toy_config, tmp_path, code, message):
    with pytest.raises(BaselineCodeError, match=message):
        _harness(toy_config, code, tmp_path)


def test_timeout(toy_config, tmp_path):
    with pytest.raises(BaselineCodeError, match="timed out"):
        _harness(toy_config, SLEEPS, tmp_path, timeout_s=3)


def test_fit_sees_train_rows_only_and_raw_copy_is_removed(toy_config, tmp_path):
    _harness(toy_config, RECORDS_FIT_ROWS, tmp_path)
    split = RunContext.create(toy_config).split()

    assert json.loads((tmp_path / "w" / "fit_rows.json").read_text()) == split.train_index
    assert not (tmp_path / "w" / "input.parquet").exists()


def test_markdown_fence_is_stripped():
    assert extract_code("```python\nx = 1\n```") == "x = 1"
    assert extract_code("x = 1") == "x = 1"


@pytest.mark.parametrize("overrides", [
    ["pipeline.nodes=[context,planner,llm_baseline,evaluator]"],
    ["pipeline.nodes=[context,llm_baseline,executor,evaluator]"],
    ["pipeline.nodes=[llm_baseline,evaluator]"],
    ["pipeline.nodes=[context,llm_baseline,evaluator]"],  # default sections include schema/target
    ["pipeline.nodes=[context,llm_baseline,evaluator]", "context.sections=[samples,target]"],
])
def test_baseline_cannot_borrow_agent_techniques(overrides):
    with pytest.raises(ValidationError, match="llm_baseline"):
        load_config(overrides=overrides)


def test_baseline_config_is_accepted():
    cfg = load_config(overrides=["pipeline.nodes=[context,llm_baseline,evaluator]", "context.sections=[samples]",
                                 "context.sample_rows=100"])
    assert cfg.llm_baseline.tier == "big"
