"""Fit on development reviews only and compare with a training-majority rule."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from .data import LABELS

N_FOLDS = 5


def _folds(dev: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    counts = dev.groupby("label")["group_id"].nunique().reindex(LABELS, fill_value=0)
    if counts.min() < N_FOLDS:
        raise ValueError(f"Need at least {N_FOLDS} development groups per label for validation.")

    labels = dev["label"]
    groups = dev["group_id"]
    if groups.is_unique:
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        return list(splitter.split(dev, labels))

    # Shuffle *group IDs* so the class counts stay attached to their groups.
    # Reject assignments missing a validation class before scoring any model.
    codes, unique = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    splitter = StratifiedGroupKFold(N_FOLDS)
    for _ in range(20):
        shuffled = rng.permutation(len(unique))[codes]
        folds = list(splitter.split(dev, labels, shuffled))
        if all(labels.iloc[valid].nunique() == len(LABELS) for _, valid in folds):
            return folds
    raise ValueError("Cannot form five grouped folds with every class. Check group sizes.")


def _pipeline(params: dict, seed: int) -> Pipeline:
    # Keep words like "no", "not" and "isn't" intact. Only text enters the pipeline.
    tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+(?:['’]\w+)*\b",
        ngram_range=tuple(params["ngram_range"]),
    )
    classifier = LogisticRegression(
        C=params["C"], class_weight=params["class_weight"], max_iter=1000, random_state=seed
    )
    return Pipeline([("tfidf", tfidf), ("classifier", classifier)])


def _cross_validate(estimator, dev: pd.DataFrame, folds: list) -> dict:
    text, labels = dev["text"], dev["label"]
    scores = []
    for train, valid in folds:
        fitted = clone(estimator).fit(text.iloc[train], labels.iloc[train])
        predictions = fitted.predict(text.iloc[valid])
        scores.append(
            f1_score(labels.iloc[valid], predictions, labels=LABELS, average=None, zero_division=0)
        )
    macro = np.mean(scores, axis=1)
    return {
        "fold_macro_f1": macro.tolist(),
        "mean_macro_f1": float(macro.mean()),
        "std_macro_f1": float(macro.std()),
        "mean_f1_by_class": dict(zip(LABELS, np.mean(scores, axis=0).tolist(), strict=True)),
    }


def _evaluate(truth: pd.Series, predictions: pd.Series) -> dict:
    """Rows are actual classes. Proportion errors are signed prediction minus reference."""
    matrix = confusion_matrix(truth, predictions, labels=LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=LABELS, zero_division=0
    )
    counts = matrix.sum(axis=0)
    delta = (counts - support) / len(truth)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(matrix.trace() / len(truth)),
        "confusion_matrix": matrix.tolist(),
        "mae_prop": float(np.abs(delta).mean()),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "predicted_count": int(counts[i]),
                "true_proportion": float(support[i] / len(truth)),
                "predicted_proportion": float(counts[i] / len(truth)),
                "delta": float(delta[i]),
            }
            for i, label in enumerate(LABELS)
        },
    }


def fit_experiment(
    development: pd.DataFrame, test: pd.DataFrame, *, seed: int = 42
) -> tuple[Pipeline, dict, pd.DataFrame]:
    """Select by mean validation macro-F1, refit once, then evaluate on the held-out set."""
    if test.empty:
        raise ValueError("The held-out set must contain reviews.")
    for column in ("review_id", "group_id"):
        if test[column].isin(development[column]).any():
            raise ValueError(f"Overlapping {column} between development and held-out sets.")

    folds = _folds(development, seed)
    baseline = DummyClassifier(strategy="most_frequent")
    cv_baseline = _cross_validate(baseline, development, folds)
    cv = []
    # First maximum wins ties, preferring unigrams, then no weighting, then smaller C.
    for width, weight, c in product((1, 2), (None, "balanced"), (0.1, 1.0, 10.0)):
        params = {"ngram_range": [1, width], "class_weight": weight, "C": c}
        scores = _cross_validate(_pipeline(params, seed), development, folds)
        cv.append({"params": params, **scores})
    best = max(cv, key=lambda row: row["mean_macro_f1"])["params"]
    model = _pipeline(best, seed).fit(development["text"], development["label"])
    baseline.fit(development["text"], development["label"])

    results = test.copy()
    results["prediction"] = model.predict(test["text"])
    results["baseline"] = baseline.predict(test["text"])
    metrics = {
        "seed": seed,
        "labels": list(LABELS),
        "folds": [development["review_id"].iloc[valid].tolist() for _, valid in folds],
        "cv": cv,
        "cv_baseline": cv_baseline,
        "best_params": best,
        "majority_class": results["baseline"].iloc[0],
        "model": _evaluate(test["label"], results["prediction"]),
        "baseline": _evaluate(test["label"], results["baseline"]),
    }
    return model, metrics, results
