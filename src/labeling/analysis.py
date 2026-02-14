"""Labeling function analysis and quality statistics.

Provides LFAnalysis for computing per-LF and aggregate metrics from
a label matrix, including coverage, overlap, conflict, and empirical
accuracy against gold labels.

Reference: snorkel/labeling/analysis.py
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from src.labeling.core import ABSTAIN, LabelingFunction

logger = logging.getLogger(__name__)


class LFAnalysis:
    """Analyzes the quality of labeling functions from a label matrix.

    Computes per-LF and aggregate statistics such as coverage, overlap,
    conflict rates, and (if gold labels are provided) empirical accuracy.

    Args:
        L: Label matrix of shape [n_examples, n_lfs] with values in
            {-1, 0, 1, ..., k-1}. -1 indicates ABSTAIN.
        lfs: Optional list of LabelingFunction objects used to generate
            display names. If not provided, LFs are named ``lf_0``, etc.

    Example::

        analysis = LFAnalysis(L=L_train, lfs=[lf1, lf2, lf3])
        print(analysis.lf_summary())
    """

    def __init__(
        self,
        L: np.ndarray,
        lfs: Optional[List[LabelingFunction]] = None,
    ) -> None:
        self.L = L
        self.n, self.m = L.shape
        if lfs is not None:
            self._lf_names = [lf.name for lf in lfs]
        else:
            self._lf_names = [f"lf_{j}" for j in range(self.m)]

    def label_coverage(self) -> float:
        """Fraction of data points with at least one non-abstain label."""
        return float(np.mean((self.L != ABSTAIN).any(axis=1)))

    def label_overlap(self) -> float:
        """Fraction of data points labeled by two or more LFs."""
        return float(np.mean((self.L != ABSTAIN).sum(axis=1) >= 2))

    def label_conflict(self) -> float:
        """Fraction of data points with conflicting labels from different LFs."""
        conflict_count = 0
        for i in range(self.n):
            labels = self.L[i, self.L[i] != ABSTAIN]
            if len(labels) >= 2 and len(set(labels)) > 1:
                conflict_count += 1
        return conflict_count / self.n if self.n > 0 else 0.0

    def lf_polarities(self) -> List[List[int]]:
        """Unique non-abstain labels produced by each LF.

        Returns:
            List of lists, where element j contains the sorted unique
            labels emitted by LF j (excluding ABSTAIN).
        """
        polarities = []
        for j in range(self.m):
            col = self.L[:, j]
            unique = sorted(set(col[col != ABSTAIN].tolist()))
            polarities.append(unique)
        return polarities

    def lf_coverages(self) -> np.ndarray:
        """Per-LF coverage: fraction of data points each LF labels.

        Returns:
            Array of shape [n_lfs] with coverage values in [0, 1].
        """
        return np.mean(self.L != ABSTAIN, axis=0)

    def lf_overlaps(self) -> np.ndarray:
        """Per-LF overlap: fraction of labeled points also labeled by another LF.

        Returns:
            Array of shape [n_lfs].
        """
        labeled = (self.L != ABSTAIN)  # [n, m]
        total_labeled = labeled.sum(axis=1)  # [n]
        overlaps = np.zeros(self.m)
        for j in range(self.m):
            # Points where LF j labels AND at least one other LF also labels
            mask = labeled[:, j] & (total_labeled >= 2)
            overlaps[j] = mask.sum() / self.n if self.n > 0 else 0.0
        return overlaps

    def lf_conflicts(self) -> np.ndarray:
        """Per-LF conflict: fraction of labeled points where LF j disagrees with another.

        Returns:
            Array of shape [n_lfs].
        """
        labeled = (self.L != ABSTAIN)
        conflicts = np.zeros(self.m)
        for j in range(self.m):
            count = 0
            for i in range(self.n):
                if not labeled[i, j]:
                    continue
                other_labels = self.L[i, labeled[i] & (np.arange(self.m) != j)]
                if len(other_labels) > 0 and any(ol != self.L[i, j] for ol in other_labels):
                    count += 1
            conflicts[j] = count / self.n if self.n > 0 else 0.0
        return conflicts

    def lf_empirical_accuracies(self, Y: np.ndarray) -> np.ndarray:
        """Per-LF empirical accuracy against gold labels.

        Args:
            Y: Gold labels of shape [n_examples].

        Returns:
            Array of shape [n_lfs] with accuracy values. NaN for LFs
            with zero coverage.
        """
        accs = np.full(self.m, np.nan)
        for j in range(self.m):
            mask = self.L[:, j] != ABSTAIN
            if mask.sum() > 0:
                accs[j] = np.mean(self.L[mask, j] == Y[mask])
        return accs

    def lf_summary(
        self,
        Y: Optional[np.ndarray] = None,
        est_weights: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Produce a comprehensive per-LF statistics DataFrame.

        Args:
            Y: Optional gold labels for empirical accuracy computation.
            est_weights: Optional estimated LF weights from a trained
                label model.

        Returns:
            DataFrame indexed by LF name with columns: Polarity,
            Coverage, Overlaps, Conflicts. Optionally includes
            Correct, Incorrect, Emp. Acc. (if Y is given) and
            Learned Weight (if est_weights is given).
        """
        polarities = self.lf_polarities()
        coverages = self.lf_coverages()
        overlaps = self.lf_overlaps()
        conflicts = self.lf_conflicts()

        data = {
            "Polarity": polarities,
            "Coverage": coverages,
            "Overlaps": overlaps,
            "Conflicts": conflicts,
        }

        if Y is not None:
            accs = self.lf_empirical_accuracies(Y)
            correct = np.zeros(self.m, dtype=int)
            incorrect = np.zeros(self.m, dtype=int)
            for j in range(self.m):
                mask = self.L[:, j] != ABSTAIN
                if mask.sum() > 0:
                    correct[j] = int(np.sum(self.L[mask, j] == Y[mask]))
                    incorrect[j] = int(np.sum(self.L[mask, j] != Y[mask]))
            data["Correct"] = correct
            data["Incorrect"] = incorrect
            data["Emp. Acc."] = accs

        if est_weights is not None:
            data["Learned Weight"] = est_weights

        df = pd.DataFrame(data, index=self._lf_names)
        df.index.name = "LF"
        return df
