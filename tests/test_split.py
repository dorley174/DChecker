from pathlib import Path

import pandas as pd
import pytest

from dchecker.data import read_reviews
from dchecker.split import split_reviews


@pytest.fixture
def reviews():
    return read_reviews(Path("data/demo/train.csv"), labeled=True)[0]


def test_demo_allocation_is_independent_of_row_order(reviews):
    dev, test = split_reviews(reviews, test_size=13)
    assert (len(dev), len(test)) == (47, 13)
    assert test.label.value_counts().to_dict() == {"positive": 5, "neutral": 4, "negative": 4}
    assert set(dev.review_id).isdisjoint(test.review_id)
    again = split_reviews(reviews.iloc[::-1], test_size=13)
    pd.testing.assert_frame_equal(test, again[1])
    assert len(split_reviews(reviews)[1]) == 12


def test_pilot_and_groups_never_cross(reviews):
    reviews["group_id"] = [f"g{i // 2}" for i in range(len(reviews))]
    reviews.loc[0, "pilot"] = True
    dev, test = split_reviews(reviews)
    assert set(dev.group_id).isdisjoint(test.group_id)
    assert (dev.group_id == "g0").sum() == 2
    assert len(test) == 12
    assert test.label.nunique() == 3


def test_invalid_split_fails_before_fit(reviews):
    with pytest.raises(ValueError, match="size"):
        split_reviews(reviews, test_size=2)
    reviews.loc[reviews.label == "neutral", "pilot"] = True
    with pytest.raises(ValueError, match="non-pilot"):
        split_reviews(reviews)
