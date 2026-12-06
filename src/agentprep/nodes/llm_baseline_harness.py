"""Runs the llm_baseline's generated code in its own process (started by
`agentprep.nodes.llm_baseline.run_generated_code`, never imported by it).

    python llm_baseline_harness.py <workdir>

Reads `<workdir>/input.parquet` (all raw rows), `<workdir>/train_index.json` and
`<workdir>/generated_code.py`; calls `fit` on the train rows only, then `transform` on
all rows; writes `<workdir>/output.parquet`. Fitting on train rows only is enforced
here, not left to the generated code, so the baseline can't leak test rows by design.
Deliberately free of agentprep imports: it only needs pandas.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


def main(workdir: Path) -> None:
    df = pd.read_parquet(workdir / "input.parquet")
    train_index = json.loads((workdir / "train_index.json").read_text(encoding="utf-8"))

    spec = importlib.util.spec_from_file_location("generated_code", workdir / "generated_code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("fit", "transform"):
        if not callable(getattr(module, name, None)):
            raise SystemExit(f"generated code does not define a function `{name}`")

    state = module.fit(df.loc[train_index].copy())
    out = module.transform(state, df.copy())
    if not isinstance(out, pd.DataFrame):
        raise SystemExit(f"transform returned {type(out).__name__}, expected a pandas DataFrame")
    # Parquet needs string column names; values are left exactly as returned.
    out.columns = [str(c) for c in out.columns]
    out.to_parquet(workdir / "output.parquet")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
