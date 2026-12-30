import json
from pathlib import Path

import joblib

from dchecker.experiment import train
from dchecker.report import export_csv, predict


def test_reproduce_public_demo_from_training_csv(tmp_path):
    metrics = train(Path("data/demo/train.csv"), tmp_path, test_size=13)
    assert metrics == json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    rows = json.loads((tmp_path / "held_out.json").read_text(encoding="utf-8"))
    model = joblib.load(tmp_path / "model.joblib")
    assert [row["review_id"] for row in rows] == metrics["test_ids"]
    assert model.predict([row["text"] for row in rows]).tolist() == [
        row["prediction"] for row in rows
    ]
    assert len(set(metrics["development_ids"]) | set(metrics["test_ids"])) == 60

    public = json.loads(Path("docs/demo.json").read_text(encoding="utf-8"))
    fields = ("review_id", "text", "product", "date", "label", "prediction")
    assert public == [{k: row[k] for k in fields} for row in rows]

    batch, _ = predict(Path("data/demo/reviews.csv"), model)
    sample = Path("examples/predictions.csv").read_text(encoding="utf-8-sig")
    assert export_csv(batch).decode("utf-8-sig").splitlines() == sample.splitlines()
    assert len(batch) == 12
    assert set(batch.review_id).isdisjoint(metrics["development_ids"] + metrics["test_ids"])
