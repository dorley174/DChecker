from datetime import date
from io import BytesIO

import pandas as pd
import pytest

from dchecker.report import distribution, export_csv, predict, select_group


class Model:
    def predict(self, texts):
        assert texts.tolist() == ["First", "Second", "Third", "Fourth"]
        return ["negative", "neutral", "positive", "neutral"]


@pytest.fixture
def batch():
    raw = (
        "text,product,date,rating\n"
        "First,A,2026-03-01,3\n"
        "Second,A,2026-03-02,5\n"
        "Third,A,,4\n"
        "Fourth,B,2026-03-02,2\n"
        "fourth,B,2026-03-02,1\n"
    )
    rows, counts = predict(raw.encode(), Model())
    assert counts["duplicates"] == 1
    assert "rating" not in rows
    return rows


def test_product_and_period_define_denominator(batch):
    assert len(select_group(batch, product="A")) == 3
    group = select_group(batch, product="A", start=date(2026, 3, 1), end=date(2026, 3, 2))
    assert group.text.tolist() == ["First", "Second"]
    summary = distribution(group)
    assert summary["count"].tolist() == [1, 1, 0]
    assert summary.share.tolist() == [0.5, 0.5, 0.0]
    assert len(select_group(batch, end=date(2026, 3, 2))) == 3
    with pytest.raises(ValueError, match="start date"):
        select_group(batch, start=date(2026, 4, 1), end=date(2026, 3, 2))


def test_empty_group_has_no_percentages(batch):
    summary = distribution(select_group(batch, product="missing"))
    assert summary["count"].sum() == 0
    assert summary.share.isna().all()


def test_export_matches_visible_rows_and_preserves_special_characters(batch):
    visible = batch[batch.prediction == "neutral"].copy()
    visible.loc[visible.index[0], "text"] = 'Música, "clear"\nlines'
    restored = pd.read_csv(BytesIO(export_csv(visible)), dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(restored, visible.reset_index(drop=True))
    assert distribution(batch).loc["neutral", "share"] == 0.5


def test_spreadsheet_formula_prefixes_are_escaped_without_editing_input():
    cells = [" =1+1", "+1", "@example", "-1", "\t=1", "1 + 1"]
    rows = pd.DataFrame({"text": cells})
    restored = pd.read_csv(BytesIO(export_csv(rows)))
    assert restored.text.tolist() == ["'" + cell for cell in cells[:-1]] + ["1 + 1"]
    assert rows.text.tolist() == cells
