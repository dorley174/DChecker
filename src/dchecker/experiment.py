"""Run one experiment and retain its split, scores and fitted pipeline locally."""

import hashlib
import json
from pathlib import Path

import joblib
import sklearn

from .data import read_reviews
from .model import fit_experiment
from .split import split_reviews


def train(source: Path, output: Path, *, test_size: int | None = None, seed: int = 42) -> dict:
    raw = source.read_bytes()
    reviews, audit = read_reviews(raw, labeled=True)
    dev, test = split_reviews(reviews, test_size=test_size, seed=seed)
    pipeline, metrics, predictions = fit_experiment(dev, test, seed=seed)
    metrics.update(
        audit=audit,
        sklearn_version=sklearn.__version__,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        development_ids=dev.review_id.tolist(),
        test_ids=test.review_id.tolist(),
    )
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output / "model.joblib", compress=3)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    predictions.to_json(output / "held_out.json", orient="records", force_ascii=False, indent=2)
    return metrics
