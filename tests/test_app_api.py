"""The local API behind the React frontend (app/backend/server.py). Toy dataset only;
the job test runs a no-LLM fixed-plan pipeline in a real subprocess."""

import json
import sys
import time

import pytest
from conftest import TOY_PLAN, fake_llm, toy_overrides

from agentprep.config import REPO_ROOT
from agentprep.graph import run_pipeline

sys.path.insert(0, str(REPO_ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app.backend.server import create_app, display_command, run_role, to_override_args  # noqa: E402


@pytest.fixture
def client(toy_config, tmp_path):
    return TestClient(create_app(base_overrides=toy_overrides(tmp_path)))


def test_options_list_datasets_plans_and_defaults(client):
    opts = client.get("/api/options").json()
    assert {"name": "toy", "task": "classification", "target_column": "label", "has_frozen_split": True,
            "floor_plan": None, "reference_plans": {}} in opts["datasets"]
    adult = next(d for d in opts["datasets"] if d["name"] == "adult")
    assert adult["reference_plans"] == {"rf": "adult_tree_v1.json", "logreg": "adult_logreg_v1.json"}
    assert opts["plans"] == ["toy_plan.json"]
    assert opts["defaults"]["data.active"] == "toy"
    assert opts["defaults"]["pipeline.nodes"] == ["context", "planner", "executor", "evaluator"]
    assert {e["name"] for e in opts["evaluators"]} == {"rf", "logreg"}


def test_override_args_and_command_are_shell_ready():
    args = to_override_args({"pipeline.nodes": ["executor", "evaluator"], "context.sample_rows": 3})
    assert args == ['pipeline.nodes=["executor", "evaluator"]', "context.sample_rows=3"]
    assert display_command(["scripts/run_linear.py", "--set", args[0]]) == \
        """python scripts/run_linear.py --set 'pipeline.nodes=["executor", "evaluator"]'"""


def test_estimate_validates_and_prices_the_rendered_prompt(client):
    assert client.post("/api/estimate", json={"overrides": {"context.format": "yaml"}}).status_code == 422

    no_llm = client.post("/api/estimate", json={"overrides": {"pipeline.nodes": ["executor", "evaluator"]}}).json()
    assert no_llm["cost_total_usd"] == 0 and not no_llm["planner"]

    est = client.post("/api/estimate", json={"repeats": 3}).json()
    assert est["input_tokens"] > 100 and est["output_tokens_source"] == "default guess"
    assert est["cost_total_usd"] == pytest.approx(3 * est["cost_per_run_usd"]) and est["cost_total_usd"] > 0
    assert "scripts/run_linear.py --repeats 3" in est["command"]


def test_runs_list_and_detail_read_the_logs(client, toy_config):
    record = run_pipeline(toy_config, label="api-test", chat_models=fake_llm(json.dumps(TOY_PLAN)))

    rows = client.get("/api/runs").json()
    assert rows[0]["run_id"] == record["run_id"] and rows[0]["label"] == "api-test"
    assert set(rows[0]["scores"]) == {"rf", "logreg"}
    assert rows[0]["role"] == "agent"

    detail = client.get(f"/api/runs/{record['run_id']}").json()
    assert [s["op"] for s in detail["plan"]["steps"]] == [s["op"] for s in TOY_PLAN["steps"]]
    assert detail["plan_origin"] == "run record"
    assert detail["calls"][0]["node"] == "planner"
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/..%2Fx").status_code in (400, 404)


def test_job_runs_the_cli_script_and_reports_run_ids(client):
    started = client.post("/api/jobs", json={
        "overrides": {"pipeline.nodes": ["executor", "evaluator"]}, "label": "job-test", "repeats": 1})
    assert started.status_code == 201, started.text
    job = started.json()
    assert "scripts/run_linear.py" in job["command"] and "--label job-test" in job["command"]

    deadline = time.time() + 120
    while job["status"] == "running" and time.time() < deadline:
        time.sleep(0.5)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "done", job["lines"]
    assert len(job["run_ids"]) == 1
    assert client.get("/api/runs").json()[0]["run_id"] == job["run_ids"][0]


def test_run_role_from_plan_source_and_plan_name():
    assert run_role("planner", None) == "agent"
    assert run_role("fixed", "adult_floor_v1.json") == "floor"
    assert run_role("fixed", "adult_tree_v1.json") == "reference"
    assert run_role("fixed", "adult_logreg_v1.json") == "reference"
    assert run_role(None, None) == "other"
    assert run_role("llm_baseline", None) == "llm_baseline"


BASELINE = {"pipeline.nodes": ["context", "llm_baseline", "evaluator"], "context.sections": ["samples"],
            "context.sample_rows": 20}


def test_estimate_and_detail_for_the_llm_baseline(client, toy_config):
    # The baseline borrows no agent technique: mixing it with planner nodes is refused.
    mixed = {**BASELINE, "pipeline.nodes": ["context", "planner", "llm_baseline", "evaluator"]}
    assert client.post("/api/estimate", json={"overrides": mixed}).status_code == 422

    est = client.post("/api/estimate", json={"overrides": BASELINE}).json()
    small = client.post("/api/estimate", json={"overrides": {**BASELINE, "context.sample_rows": 5}}).json()
    assert est["planner"] and est["input_tokens"] > small["input_tokens"] > 100

    from test_llm_baseline import GOOD_CODE, _baseline_config

    record = run_pipeline(_baseline_config(toy_config), label="b", chat_models=fake_llm(json.dumps({"code": GOOD_CODE})))
    detail = client.get(f"/api/runs/{record['run_id']}").json()
    assert detail["generated_code"] == GOOD_CODE
    assert detail["summary"]["role"] == "llm_baseline"
    assert detail["summary"]["planner_model"] == toy_config.models.big.name
    assert detail["summary"]["context_sample_rows"] == 10
