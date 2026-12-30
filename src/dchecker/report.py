"""Batch inference and the two different scopes of a review report."""

from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from .data import LABELS, read_reviews


def predict(source: Path | bytes, model: Pipeline) -> tuple[pd.DataFrame, dict[str, int]]:
    rows, audit = read_reviews(source)
    rows["prediction"] = model.predict(rows["text"])
    return rows, audit


def select_group(
    rows: pd.DataFrame,
    *,
    product: str | None = None,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """An active date filter excludes undated rows. Boundaries are inclusive."""
    if start and end and start > end:
        raise ValueError("The start date must be on or before the end date.")
    if product is not None:
        rows = rows[rows["product"] == product]
    if start:
        rows = rows[rows.date >= start.isoformat()]
    if end:
        rows = rows[rows.date.ne("") & (rows.date <= end.isoformat())]
    return rows


def distribution(group: pd.DataFrame) -> pd.DataFrame:
    counts = group.prediction.value_counts().reindex(LABELS, fill_value=0)
    return pd.DataFrame(
        {"count": counts, "share": counts / len(group) if len(group) else None}
    ).rename_axis("sentiment")


def export_csv(rows: pd.DataFrame) -> bytes:
    """Keep row order and protect spreadsheet users against formula-like input."""

    def guard(value: str) -> str:
        if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\r", "\n", "\t")):
            return "'" + value
        return value

    safe = rows.map(guard)
    return safe.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
