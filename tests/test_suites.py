"""Test suites (suites/<name>.yaml): loading, placeholder resolution per dataset, the
real full_test staying valid against the config, and a suite job through the API
(fixed plans only, real subprocess of scripts/run_suite.py, no LLM)."""

import json
import sys
import time

import pytest
import yaml
from conftest import toy_overrides
from pydantic import ValidationError

from agentprep.config import REPO_ROOT, load_config
from agentprep.suites import list_suites, load_suite, resolve

sys.path.insert(0, str(REPO_ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app.backend.server import create_app  # noqa: E402

TOY_SUITE = {
    "name": "mini", "version": 3, "description": "toy suite", "repeats": 2,
    "configs": [
        {"label": "fixed-twice", "set": {"pipeline.nodes": ["executor", "evaluator"]}},
        {"label": "fixed-once", "repeats": 1,
         "set": {"pipeline.nodes": ["executor", "evaluator"], "pipeline.fixed_plan": "{floor_plan}"}},
        {"label": "needs-ref", "repeats": 1,
         "set": {"pipeline.nodes": ["executor", "evaluator"], "pipeline.fixed_plan": "{reference_plans.rf}"}},
    ],
}


@pytest.fixture
def suite_overrides(toy_config, tmp_path):
    (tmp_path / "suites").mkdir()
    (tmp_path / "suites" / "mini.yaml").write_text(yaml.safe_dump(TOY_SUITE), encoding="utf-8")
    return toy_overrides(tmp_path) + [f"paths.suites={(tmp_path / 'suites').as_posix()}",
                                      "data.catalog.toy.floor_plan=toy_plan.json"]


def test_full_test_resolves_on_adult_and_every_entry_is_a_valid_config():
    config = load_config()
    assert "full_test" in list_suites(config)
    suite = load_suite(config, "full_test")
    entries = resolve(suite, config.model_copy(update={"data": config.data.model_copy(update={"active": "adult"})}))
    assert not [e for e in entries if e.skipped]
    assert len({e.label for e in entries}) == len(entries)  # labels identify configurations in the logs
    ref = next(e for e in entries if e.label == "M1-ref-logreg")
    assert ref.overrides["pipeline.fixed_plan"] == "adult_logreg_v1.json" and ref.repeats == 1
    for e in entries:  # the suite must not go stale against config validators
        load_config(overrides=["data.active=adult", *e.override_args()])


def test_missing_placeholder_skips_the_entry_with_a_reason(suite_overrides):
    config = load_config(overrides=suite_overrides)
    entries = {e.label: e for e in resolve(load_suite(config, "mini"), config)}
    assert entries["fixed-twice"].repeats == 2 and not entries["fixed-twice"].skipped
    assert entries["fixed-once"].overrides["pipeline.fixed_plan"] == "toy_plan.json"
    assert entries["needs-ref"].skipped == "dataset 'toy' has no reference_plans.rf"


def test_bad_suites_are_refused(suite_overrides, tmp_path):
    config = load_config(overrides=suite_overrides)
    with pytest.raises(FileNotFoundError):
        load_suite(config, "nope")
    with pytest.raises(FileNotFoundError):
        load_suite(config, "../config")
    (tmp_path / "suites" / "typo.yaml").write_text(yaml.safe_dump({**TOY_SUITE, "repeat": 2}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_suite(config, "typo")


def test_suite_estimate_and_job_through_the_api(suite_overrides):
    client = TestClient(create_app(base_overrides=suite_overrides))
    assert {"name": "mini", "version": 3, "description": "toy suite"} in client.get("/api/options").json()["suites"]

    est = client.post("/api/suites/mini/estimate", json={}).json()
    assert est["total_runs"] == 3 and est["cost_total_usd"] == 0 and est["dataset"] == "toy"
    assert [e["skipped"] is None for e in est["entries"]] == [True, True, False]
    assert "scripts/run_suite.py --suite mini" in est["command"]
    assert client.post("/api/suites/nope/estimate", json={}).status_code == 404

    started = client.post("/api/jobs", json={"suite": "mini"})
    assert started.status_code == 201, started.text
    job = started.json()
    assert job["label"] == "suite:mini v3" and job["repeats"] == 3 and job["suite"] == "mini"
    deadline = time.time() + 180
    while job["status"] == "running" and time.time() < deadline:
        time.sleep(0.5)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "done", job["lines"]
    assert len(job["run_ids"]) == 3 and job["stage"]["label"] == "fixed-once"

    config = load_config(overrides=suite_overrides)
    records = [json.loads(line) for line in (config.path("logs") / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["label"] for r in records] == ["fixed-twice", "fixed-twice", "fixed-once"]
    assert all(r["suite"] == {"name": "mini", "version": 3} and r["status"] == "ok" for r in records)
