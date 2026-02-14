"""Baseline labeling models for comparison.

Provides simple baselines that do not learn LF accuracies:
- MajorityLabelVoter: takes the majority vote across LFs
- RandomVoter: assigns random probabilistic labels

Reference: snorkel/labeling/model/baselines.py
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.labeling.core import ABSTAIN
from src.utils.core import probs_to_preds

logger = logging.getLogger(__name__)


class MajorityLabelVoter:
    """Baseline that assigns the majority vote across labeling functions.

    For each data point, counts the votes from each LF (ignoring abstains)
    and returns the normalized vote distribution as probabilities.

    Args:
        cardinality: Number of label classes. Defaults to 2.

    Example::

        voter = MajorityLabelVoter(cardinality=2)
        probs = voter.predict_proba(L_train)
    """

    def __init__(self, cardinality: int = 2) -> None:
        self.cardinality = cardinality

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        """Compute per-class vote fractions for each data point.

        Args:
            L: Label matrix of shape [n, m].

        Returns:
            Probability matrix of shape [n, k] with normalized vote counts.
        """
        n = L.shape[0]
        k = self.cardinality
        probs = np.zeros((n, k), dtype=np.float64)

        for i in range(n):
            votes = L[i][L[i] != ABSTAIN]
            if len(votes) == 0:
                probs[i] = 1.0 / k  # Uniform if no votes
            else:
                for label in votes:
                    probs[i, int(label)] += 1.0
                probs[i] /= probs[i].sum()

        return probs

    def predict(
        self,
        L: np.ndarray,
        return_probs: bool = False,
        tie_break_policy: str = "abstain",
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generate hard predictions via majority vote.

        Args:
            L: Label matrix of shape [n, m].
            return_probs: If True, also return probabilities.
            tie_break_policy: Strategy for breaking ties.

        Returns:
            Integer predictions of shape [n].
        """
        probs = self.predict_proba(L)
        preds = probs_to_preds(probs, tie_break_policy=tie_break_policy)
        if return_probs:
            return preds, probs
        return preds

    def score(
        self,
        L: np.ndarray,
        Y: np.ndarray,
        metrics: Optional[List[str]] = None,
        tie_break_policy: str = "abstain",
    ) -> Dict[str, float]:
        """Score majority vote predictions against gold labels."""
        from src.analysis.scorer import Scorer

        if metrics is None:
            metrics = ["accuracy"]
        preds, probs = self.predict(L, return_probs=True, tie_break_policy=tie_break_policy)
        scorer = Scorer(metrics=metrics)
        return scorer.score(golds=Y, preds=preds, probs=probs)


class RandomVoter:
    """Baseline that assigns random probabilistic labels.

    Useful as a lower bound for label model performance.

    Args:
        cardinality: Number of label classes. Defaults to 2.
    """

    def __init__(self, cardinality: int = 2) -> None:
        self.cardinality = cardinality

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        """Generate random class probabilities for each data point.

        Args:
            L: Label matrix of shape [n, m]. Used only for n.

        Returns:
            Probability matrix of shape [n, k].
        """
        n = L.shape[0]
        k = self.cardinality
        raw = np.random.dirichlet(np.ones(k), size=n)
        return raw

    def predict(
        self,
        L: np.ndarray,
        return_probs: bool = False,
        tie_break_policy: str = "random",
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generate random predictions."""
        probs = self.predict_proba(L)
        preds = probs_to_preds(probs, tie_break_policy=tie_break_policy)
        if return_probs:
            return preds, probs
        return preds
