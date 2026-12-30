import json
from itertools import product

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from dchecker.data import LABELS
from dchecker.model import _folds, fit_experiment


@pytest.fixture
def partitions():
    phrases = {"negative": "isn't good", "neutral": "includes cable", "positive": "no noise"}
    rows = []
    for label, phrase in phrases.items():
        for i in range(9 if label == "positive" else 6):
            key = f"{label}-{i}"
            rows.append((key, key, f"{phrase} speaker{i}", label))
    columns = ["review_id", "group_id", "text", "label"]
    held_out = [(key, key, f"unseen {phrases[key]}", key) for key in LABELS]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(held_out, columns=columns)


def test_experiment_uses_only_fold_training_text_and_reports_both_systems(partitions, monkeypatch):
    dev, test = partitions
    fitted_on = []
    original = TfidfVectorizer.fit_transform

    def trace_fit(vectorizer, docs, *args, **kwargs):
        fitted_on.append(set(docs))
        return original(vectorizer, docs, *args, **kwargs)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", trace_fit)
    model, metrics, results = fit_experiment(dev, test)

    json.dumps(metrics, allow_nan=False)
    assert len(metrics["folds"]) == 5
    assert sorted(key for fold in metrics["folds"] for key in fold) == sorted(dev.review_id)
    training_sets = [set(dev.loc[~dev.review_id.isin(ids), "text"]) for ids in metrics["folds"]]
    assert fitted_on == training_sets * 12 + [set(dev.text)]
    vocab = model.named_steps["tfidf"].vocabulary_
    assert {"isn't", "no"} <= vocab.keys()
    assert "unseen" not in vocab
    pd.testing.assert_frame_equal(test, results[test.columns])
    assert results.prediction.tolist() == model.predict(test.text).tolist()

    params = [row["params"] for row in metrics["cv"]]
    assert {(p["ngram_range"][1], p["class_weight"], p["C"]) for p in params} == set(
        product((1, 2), (None, "balanced"), (0.1, 1, 10))
    )
    best = max(metrics["cv"], key=lambda row: row["mean_macro_f1"])
    assert metrics["best_params"] == best["params"]
    for row in [*metrics["cv"], metrics["cv_baseline"]]:
        assert len(row["fold_macro_f1"]) == 5
        assert set(row["mean_f1_by_class"]) == set(LABELS)
        assert row["mean_macro_f1"] == pytest.approx(sum(row["fold_macro_f1"]) / 5)

    assert metrics["majority_class"] == "positive"
    assert results.baseline.tolist() == ["positive"] * 3
    baseline = metrics["baseline"]
    assert baseline["macro_f1"] == pytest.approx(1 / 6)
    assert baseline["accuracy"] == pytest.approx(1 / 3)
    assert baseline["confusion_matrix"] == [[0, 0, 1]] * 3
    assert baseline["mae_prop"] == pytest.approx(4 / 9)
    assert baseline["per_class"]["positive"]["delta"] == pytest.approx(2 / 3)
    assert baseline["per_class"]["negative"]["delta"] == pytest.approx(-1 / 3)


def test_grouped_folds_are_repeatable_and_keep_related_reviews_together(partitions):
    dev, _ = partitions
    dev.loc[1, "group_id"] = dev.loc[0, "group_id"]
    first = _folds(dev, seed=7)
    second = _folds(dev, seed=7)
    for (train, valid), (_, repeated) in zip(first, second, strict=True):
        assert valid.tolist() == repeated.tolist()
        assert set(dev.iloc[valid].label) == set(LABELS)
        assert set(dev.iloc[train].group_id).isdisjoint(dev.iloc[valid].group_id)


@pytest.mark.parametrize("column", ["group_id", "review_id"])
def test_rejects_leakage_across_partitions(partitions, column):
    dev, test = partitions
    test.loc[0, column] = dev.loc[0, column]
    with pytest.raises(ValueError, match=column):
        fit_experiment(dev, test)


def test_rejects_too_few_independent_examples_per_label(partitions):
    dev, test = partitions
    dev.loc[dev.label == "neutral", "group_id"] = "shared"
    with pytest.raises(ValueError, match="5 development groups"):
        fit_experiment(dev, test)
