"""Core utility functions.

Provides helpers for converting between probabilistic labels and hard
predictions, and for filtering unlabeled data points.

Reference: snorkel/utils/core.py, snorkel/labeling/utils.py
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.labeling.core import ABSTAIN


def probs_to_preds(
    probs: np.ndarray,
    tie_break_policy: str = "random",
    tol: float = 1e-5,
) -> np.ndarray:
    """Convert a probability matrix to hard integer predictions.

    For each row, selects the class with the highest probability. When
    multiple classes are tied (within tolerance), the tie_break_policy
    determines the output.

    Args:
        probs: Probability matrix of shape [n, k].
        tie_break_policy: Strategy for breaking ties:
            - "abstain": return ABSTAIN (-1) for tied predictions.
            - "random": deterministic hash-based tie-breaking.
            - "true-random": random selection among tied classes.
        tol: Tolerance for detecting ties between probabilities.

    Returns:
        Integer predictions of shape [n] with values in {-1, 0, ..., k-1}.
    """
    n, k = probs.shape
    preds = np.full(n, ABSTAIN, dtype=np.int64)

    for i in range(n):
        max_prob = probs[i].max()
        tied = np.where(np.abs(probs[i] - max_prob) < tol)[0]

        if len(tied) == 1:
            preds[i] = tied[0]
        elif tie_break_policy == "abstain":
            preds[i] = ABSTAIN
        elif tie_break_policy == "random":
            # Deterministic tie-breaking based on index
            preds[i] = tied[hash(i) % len(tied)]
        elif tie_break_policy == "true-random":
            preds[i] = np.random.choice(tied)
        else:
            raise ValueError(f"Unknown tie_break_policy: {tie_break_policy}")

    return preds


def filter_unlabeled_dataframe(
    X: pd.DataFrame,
    y: np.ndarray,
    L: np.ndarray,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Filter out data points not covered by any labeling function.

    Removes rows where all LFs abstained, returning the filtered
    DataFrame and corresponding probabilistic labels.

    Args:
        X: Data points as a pandas DataFrame.
        y: Probabilistic labels of shape [n, k] from the label model.
        L: Label matrix of shape [n, m].

    Returns:
        Tuple of (filtered_X, filtered_y) containing only data points
        where at least one LF provided a non-abstain label.
    """
    mask = (L != ABSTAIN).any(axis=1)
    return X.loc[mask].reset_index(drop=True), y[mask]
