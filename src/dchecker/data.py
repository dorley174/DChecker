"""Read local review CSV files without using ratings or extra columns as inputs."""

import csv
import unicodedata
from collections.abc import Iterator
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd

LABELS = ("negative", "neutral", "positive")


def _records(source: Path | bytes, labeled: bool) -> Iterator[tuple[int, dict[str, str]]]:
    raw = source if isinstance(source, bytes) else source.read_bytes()
    try:
        contents = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be encoded as UTF-8.") from exc
    if "\x00" in contents:
        raise ValueError("Unexpected NUL byte. Choose a UTF-8 CSV file.")

    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    try:
        header = [name.strip().casefold() for name in next(reader, [])]
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError("CSV needs a header with unique, non-empty column names.")
        for field in ("text", "label") if labeled else ("text",):
            if field not in header:
                raise ValueError(f"Missing required column '{field}'. Use a comma-separated CSV.")

        for values in reader:
            if not values:
                yield reader.line_num, {"text": ""}
                continue
            if len(values) != len(header):
                raise ValueError(
                    f"Line {reader.line_num}: expected {len(header)} fields, got {len(values)}."
                )
            yield reader.line_num, dict(zip(header, values, strict=True))
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV near line {reader.line_num}: {exc}.") from exc


def _flag(row: dict[str, str], field: str, line: int) -> bool:
    value = row.get(field, "").strip().casefold()
    if value not in ("", "0", "1", "false", "true"):
        raise ValueError(f"Line {line}: {field} must be true, false, 1, 0 or blank.")
    return value in ("true", "1")


def _review(row: dict[str, str], line: int, labeled: bool) -> dict[str, str | bool]:
    stamp = row.get("date", "").strip()
    if stamp:
        try:
            if date.fromisoformat(stamp).isoformat() != stamp:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Line {line}: invalid date. Use YYYY-MM-DD or leave blank.") from exc

    review: dict[str, str | bool] = {
        "review_id": row.get("review_id", f"row-{line}").strip(),
        "text": row["text"],
        "product": row.get("product", "").strip(),
        "date": stamp,
    }
    if labeled:
        label = row["label"].strip().casefold()
        if label not in (*LABELS, "unresolved"):
            raise ValueError(f"Line {line}: expected a label in {LABELS} or 'unresolved'.")
        review.update(
            label=label,
            mixed=_flag(row, "mixed", line),
            group_id=row.get("group_id", "").strip(),
            pilot=_flag(row, "pilot", line),
        )
    return review


def _merge_annotations(first: dict, duplicate: dict, line: int) -> None:
    if first["label"] != duplicate["label"]:
        raise ValueError(f"Line {line}: duplicate text has conflicting labels.")
    group = duplicate["group_id"]
    if group and first["group_id"] and group != first["group_id"]:
        raise ValueError(f"Line {line}: duplicate text has conflicting group_id values.")
    # A later copy can identify the first as a pilot or as part of a near-duplicate group.
    first["group_id"] = first["group_id"] or group
    first["pilot"] |= duplicate["pilot"]
    first["mixed"] |= duplicate["mixed"]


def read_reviews(
    source: Path | bytes, *, labeled: bool = False
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return accepted reviews and mutually exclusive row counts.

    Keep the first text, ID, product and date for each NFKC, case-folded,
    whitespace-normalized text. Drop unknown columns and ignore annotation
    fields during inference. Empty product and date fields stay empty strings.
    """
    counts = {"input_rows": 0, "empty_text": 0, "duplicates": 0, "unresolved": 0, "retained": 0}
    reviews: dict[str, dict] = {}
    ids = set()
    for line, row in _records(source, labeled):
        counts["input_rows"] += 1
        key = " ".join(unicodedata.normalize("NFKC", row["text"]).casefold().split())
        if not key:
            counts["empty_text"] += 1
            continue
        review = _review(row, line, labeled)
        if not review["review_id"] or review["review_id"] in ids:
            raise ValueError(f"Line {line}: review_id must be non-empty and unique.")
        ids.add(review["review_id"])

        if key in reviews:
            if labeled:
                _merge_annotations(reviews[key], review, line)
            counts["duplicates"] += 1
            continue
        reviews[key] = review

    accepted = []
    for review in reviews.values():
        if review.get("label") == "unresolved":
            counts["unresolved"] += 1
            continue
        if labeled:
            review["group_id"] = review["group_id"] or review["review_id"]
        accepted.append(review)

    if not accepted:
        raise ValueError("No usable reviews remain. Check the text and any unresolved labels.")
    frame = pd.DataFrame.from_records(accepted)
    counts["retained"] = len(frame)
    if labeled:
        counts.update({label: int((frame["label"] == label).sum()) for label in LABELS})
    return frame, counts
