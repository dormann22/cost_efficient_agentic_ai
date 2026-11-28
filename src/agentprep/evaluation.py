from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

from agentprep.config import Config, load_config
from agentprep.data import load_split

# Fixed downstream evaluators. Every score in the thesis is relative to one of these;
# changing a model or its params invalidates earlier results, so bump its `version`
# (logged in every run record) if that ever happens. Which evaluators run, and which
# one is primary, is chosen in config (`evaluation.evaluators`, `evaluation.primary`).
#
# - rf (primary, decided 2026-11-28): robust, the main quality number.
# - logreg (secondary, added 2026-11-28): deliberately *sensitive* to preprocessing.
#   On Adult, RF barely reacts to it (floor 0.701 vs handmade 0.705 F1), so RF alone
#   can't tell good preprocessing from bad. No internal scaling on purpose: whether
#   features are scaled/encoded sensibly is exactly what it should pick up.
FIXED_MODEL_PARAMS = dict(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    n_jobs=-1,
)
LOGREG_PARAMS = dict(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
)


@dataclass(frozen=True)
class Evaluator:
    version: str
    make: Callable[[int], ClassifierMixin]  # seed -> unfitted model


EVALUATORS: dict[str, Evaluator] = {
    "rf": Evaluator("rf-v1", lambda seed: RandomForestClassifier(**FIXED_MODEL_PARAMS, random_state=seed)),
    "logreg": Evaluator("logreg-v1", lambda seed: LogisticRegression(**LOGREG_PARAMS, random_state=seed)),
}


def train_and_score(
    processed_df: pd.DataFrame, config: Config | None = None, model: str = "rf"
) -> dict[str, float]:
    """Fit one fixed downstream model (`EVALUATORS[model]`) on the frozen train split,
    score it on the frozen test split.

    `processed_df` must:
      - keep the original row index produced by `load_raw_dataset` and every row of
        the frozen split (dropping rows raises: it would change the test set),
      - keep the target column under its original name holding the dataset's
        original raw labels (feature preprocessing should not alter it —
        this function does the positive/negative binarization itself),
      - otherwise be fully numeric with no missing values, since that's what
        preprocessing exists to guarantee.
    """
    config = config or load_config()
    dataset_cfg = config.active_dataset()
    split = load_split(config.data.active, config.path("data_processed"))

    target_column = dataset_cfg.target_column
    positive_class = str(dataset_cfg.positive_class).strip()

    frozen_index = set(split.train_index) | set(split.test_index)
    missing = frozen_index - set(processed_df.index)
    if missing:
        raise ValueError(
            f"processed_df is missing {len(missing)} row(s) present in the frozen split "
            f"(e.g. {sorted(missing)[:5]}). Preprocessing must preserve the original row index."
        )

    def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        if target_column not in frame.columns:
            raise ValueError(f"processed_df is missing the target column {target_column!r}")
        # Comparison-only strip so raw label formatting (e.g. " >50K") is
        # matched correctly, without ever mutating processed_df itself.
        y = (frame[target_column].astype(str).str.strip() == positive_class).astype(int)
        X = frame.drop(columns=[target_column])
        non_numeric = X.select_dtypes(exclude="number").columns
        if len(non_numeric) > 0:
            raise ValueError(
                f"processed_df has non-numeric feature column(s) {list(non_numeric)}; "
                "train_and_score requires fully numeric, preprocessed input."
            )
        if X.isna().any().any():
            raise ValueError("processed_df has missing values in its feature columns.")
        return X, y

    X_train, y_train = _xy(processed_df.loc[split.train_index])
    X_test, y_test = _xy(processed_df.loc[split.test_index])

    estimator = EVALUATORS[model].make(config.project.seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X_train, y_train)
    predictions = estimator.predict(X_test)

    average = config.evaluation.f1_average
    scores = {
        "f1": f1_score(y_test, predictions, average=average),
        "precision": precision_score(y_test, predictions, average=average),
        "recall": recall_score(y_test, predictions, average=average),
    }
    if isinstance(estimator, LogisticRegression):
        # Non-convergence on badly scaled features is a preprocessing signal, not a
        # crash: record it next to the score.
        scores["converged"] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return scores


def score_all(processed_df: pd.DataFrame, config: Config | None = None) -> dict[str, dict]:
    """Scores from every evaluator enabled in `evaluation.evaluators`, keyed by name."""
    config = config or load_config()
    return {name: train_and_score(processed_df, config, name) for name in config.evaluation.evaluators}
