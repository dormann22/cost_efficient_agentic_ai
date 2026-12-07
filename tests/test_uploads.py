"""Dataset upload: preview, registration (catalog entry, frozen split, floor plan) and
a full fixed-plan run on the uploaded dataset. Everything under tmp_path."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import toy_overrides

from agentprep.config import REPO_ROOT, load_config
from agentprep.data import load_raw_dataset, load_verified_split
from agentprep.graph import run_pipeline
from agentprep.uploads import UploadError, make_floor_plan, register

sys.path.insert(0, str(REPO_ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app.backend.server import create_app  # noqa: E402


def churn_csv(sep=";") -> bytes:
    """A small 'dirty' CSV: European separator, text, missing numbers, bool, text labels."""
    rng = np.random.default_rng(1)
    n = 120
    tenure = rng.integers(0, 72, n).astype(float)
    tenure[::9] = np.nan
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "tenure": tenure,
        "contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "paperless": rng.choice([True, False], n),
        "churn": np.where(np.nan_to_num(tenure, nan=10) < 20, "Yes", "No"),
    })
    return df.to_csv(index=False, sep=sep).encode("utf-8")


@pytest.fixture
def client(toy_config, tmp_path):
    return TestClient(create_app(base_overrides=toy_overrides(tmp_path)))


def test_preview_detects_separator_and_lists_target_values(client):
    res = client.post("/api/datasets/preview", files={"file": ("churn.csv", churn_csv(), "text/csv")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["sep"] == ";" and body["n_rows"] == 120
    churn = next(c for c in body["columns"] if c["name"] == "churn")
    assert {v["value"] for v in churn["values"]} == {"Yes", "No"}


def test_upload_registers_dataset_and_floor_plan_runs(client, toy_config, tmp_path):
    form = {"name": "churn", "target_column": "churn", "positive_class": "Yes"}
    res = client.post("/api/datasets", data=form, files={"file": ("churn.csv", churn_csv(), "text/csv")})
    assert res.status_code == 201, res.text
    assert res.json()["floor_plan"] == "uploads/churn_floor_v1.json"

    opts = client.get("/api/options").json()
    churn = next(d for d in opts["datasets"] if d["name"] == "churn")
    assert churn["has_frozen_split"] and churn["floor_plan"] == "uploads/churn_floor_v1.json"
    assert "uploads/churn_floor_v1.json" in opts["plans"]

    # The uploaded dataset is a normal catalog entry: load, verify split, run the floor.
    config = load_config(overrides=toy_overrides(tmp_path) + [
        "data.active=churn", "pipeline.nodes=[executor,evaluator]", "pipeline.fixed_plan=uploads/churn_floor_v1.json"])
    df = load_raw_dataset(config)
    assert len(load_verified_split(df, "churn", config.path("data_processed")).test_index) == 24
    record = run_pipeline(config, label="floor")
    assert record["status"] == "ok", record["error"]
    assert record["config"]["data"]["catalog"]["churn"]["sep"] == ";"  # snapshotted with the run

    # The pure-LLM baseline and the stats context accept it too (estimate renders the prompt).
    est = client.post("/api/estimate", json={"overrides": {"data.active": "churn", "context.sections": ["schema", "target", "stats"]}})
    assert est.status_code == 200 and est.json()["input_tokens"] > 100

    again = client.post("/api/datasets", data=form, files={"file": ("churn.csv", churn_csv(), "text/csv")})
    assert again.status_code == 422 and "already exists" in again.json()["detail"]


@pytest.mark.parametrize("form, message", [
    ({"name": "Bad Name", "target_column": "churn", "positive_class": "Yes"}, "name:"),
    ({"name": "x", "target_column": "nope", "positive_class": "Yes"}, "not in the file"),
    ({"name": "x", "target_column": "churn", "positive_class": "Maybe"}, "not a value"),
    ({"name": "x", "target_column": "customer_id", "positive_class": "C0001"}, "at least 2 rows"),
])
def test_bad_uploads_are_refused(toy_config, form, message):
    with pytest.raises(UploadError, match=message):
        register(toy_config, form["name"], churn_csv(), form["target_column"], form["positive_class"])


def test_floor_plan_encodes_text_and_bool_and_imputes_numbers():
    df = pd.read_csv(pd.io.common.StringIO(churn_csv(",").decode()))
    plan = make_floor_plan(df, "churn")
    by_op = {s["op"]: s["columns"] for s in plan["steps"]}
    assert by_op["impute"] == ["tenure"]
    assert set(by_op["encode"]) == {"customer_id", "contract", "paperless"}
    assert "churn" not in json.dumps(plan)
