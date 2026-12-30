"""Reserve a held-out sample before model selection."""

from math import ceil

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import LABELS
from .model import N_FOLDS


def split_reviews(
    reviews: pd.DataFrame, *, test_size: int | None = None, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratify by label. Keep related rows together and pilots in development."""
    frame = reviews.sort_values("review_id", ignore_index=True)
    size = ceil(len(frame) / 5) if test_size is None else test_size
    groups = frame["group_id"]
    pilot = groups.isin(groups[frame["pilot"]])
    eligible = frame.loc[~pilot]
    if not len(LABELS) <= size <= min(len(eligible), len(frame) - len(LABELS) * N_FOLDS):
        raise ValueError(
            "Check test size and pilot flags. Reserve at least one test row per class."
        )
    counts = frame.groupby("label").group_id.nunique().reindex(LABELS, fill_value=0)
    if counts.min() < N_FOLDS + 1 or eligible.label.nunique() != len(LABELS):
        raise ValueError("Each label needs five development groups and a non-pilot test group.")

    if groups.is_unique and not pilot.any():
        dev, test = train_test_split(frame, test_size=size, stratify=frame.label, random_state=seed)
        available = dev.label.value_counts().reindex(LABELS, fill_value=0)
        if test.label.nunique() == len(LABELS) and available.min() >= N_FOLDS:
            return dev.reset_index(drop=True), test.reset_index(drop=True)

    # With unequal groups an exact stratified allocation might be impossible.
    # Choose only by size and class counts, without reading texts or fitting a model.
    target = frame.label.value_counts().reindex(LABELS).to_numpy() * size / len(frame)
    by_group = pd.crosstab(groups, frame.label).loc[:, list(LABELS)]
    pool = by_group.loc[eligible.group_id.unique()]
    rng = np.random.default_rng(seed)
    best = None
    best_score = float("inf")
    for _ in range(256):
        # Consider every prefix of a random ordering of the eligible groups.
        order = rng.permutation(len(pool))
        sample = pool.to_numpy()[order]
        actual = sample.cumsum(axis=0)
        remaining = counts.to_numpy() - (sample > 0).cumsum(axis=0)
        scores = np.abs(actual.sum(axis=1) - size) + np.abs(actual - target).sum(axis=1)
        scores[((actual == 0) | (remaining < N_FOLDS)).any(axis=1)] = np.inf
        index = scores.argmin()
        if scores[index] < best_score:
            best, best_score = pool.index[order[: index + 1]], scores[index]
    if best is None:
        raise ValueError("Could not allocate all classes. Check test size, group sizes and pilots.")
    held_out = groups.isin(best)
    return frame[~held_out].reset_index(drop=True), frame[held_out].reset_index(drop=True)
