"""Multi-metric scorer for evaluating label quality.

Provides the Scorer class for computing accuracy, F1, precision, recall,
and other metrics on predictions versus gold labels, with support for
abstaining predictions.

Reference: snorkel/analysis/scorer.py
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.labeling.core import ABSTAIN

logger = logging.getLogger(__name__)

# Registry of built-in metric functions.
# Each takes (golds, preds) or (golds, probs) as appropriate.
_METRIC_REGISTRY: Dict[str, Callable] = {
    "accuracy": lambda g, p, **kw: accuracy_score(g, p),
    "precision": lambda g, p, **kw: precision_score(g, p, average="binary", zero_division=0),
    "recall": lambda g, p, **kw: recall_score(g, p, average="binary", zero_division=0),
    "f1": lambda g, p, **kw: f1_score(g, p, average="binary", zero_division=0),
    "f1_micro": lambda g, p, **kw: f1_score(g, p, average="micro", zero_division=0),
    "f1_macro": lambda g, p, **kw: f1_score(g, p, average="macro", zero_division=0),
    "matthews_corrcoef": lambda g, p, **kw: matthews_corrcoef(g, p),
}


class Scorer:
    """Evaluates predictions against gold labels using multiple metrics.

    Supports built-in metrics (accuracy, f1, precision, recall, etc.) and
    user-provided custom metric functions. Handles abstaining predictions
    by filtering them out before computing metrics.

    Args:
        metrics: List of built-in metric names to compute. Available:
            accuracy, precision, recall, f1, f1_micro, f1_macro,
            matthews_corrcoef, roc_auc.
        custom_metric_funcs: Optional mapping of metric name to callable.
            Each callable should accept (golds, preds, probs) and return
            a float.
        abstain_label: Label value representing abstentions. Points with
            this prediction are excluded from metric computation.
            Defaults to -1.

    Example::

        scorer = Scorer(metrics=["accuracy", "f1"])
        results = scorer.score(golds=Y_gold, preds=Y_pred)
        # {"accuracy": 0.85, "f1": 0.82}
    """

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        custom_metric_funcs: Optional[Mapping[str, Callable[..., float]]] = None,
        abstain_label: Optional[int] = ABSTAIN,
    ) -> None:
        self.metrics = metrics or ["accuracy"]
        self.custom_metric_funcs = dict(custom_metric_funcs or {})
        self.abstain_label = abstain_label

    def score(
        self,
        golds: np.ndarray,
        preds: Optional[np.ndarray] = None,
        probs: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute all configured metrics.

        Args:
            golds: Gold labels of shape [n].
            preds: Predicted integer labels of shape [n].
            probs: Predicted probabilities of shape [n, k].

        Returns:
            Dictionary mapping metric names to float scores.

        Raises:
            ValueError: If neither preds nor probs is provided.
        """
        if preds is None and probs is None:
            raise ValueError("At least one of preds or probs must be provided.")

        results: Dict[str, float] = {}

        # Filter out abstained predictions
        if preds is not None and self.abstain_label is not None:
            mask = preds != self.abstain_label
            golds_filtered = golds[mask]
            preds_filtered = preds[mask]
            probs_filtered = probs[mask] if probs is not None else None

            # Report coverage
            results["coverage"] = float(mask.mean())
        else:
            golds_filtered = golds
            preds_filtered = preds
            probs_filtered = probs

        if preds_filtered is not None and len(preds_filtered) == 0:
            logger.warning("All predictions are abstains. Returning NaN for all metrics.")
            return {name: float("nan") for name in self.metrics}

        for metric_name in self.metrics:
            if metric_name == "roc_auc":
                if probs_filtered is not None and len(probs_filtered) > 0:
                    try:
                        if probs_filtered.ndim == 2 and probs_filtered.shape[1] == 2:
                            results[metric_name] = roc_auc_score(
                                golds_filtered, probs_filtered[:, 1]
                            )
                        else:
                            results[metric_name] = roc_auc_score(
                                golds_filtered, probs_filtered, multi_class="ovr"
                            )
                    except ValueError:
                        results[metric_name] = float("nan")
                else:
                    results[metric_name] = float("nan")
            elif metric_name in _METRIC_REGISTRY:
                if preds_filtered is not None and len(preds_filtered) > 0:
                    results[metric_name] = _METRIC_REGISTRY[metric_name](
                        golds_filtered, preds_filtered
                    )
                else:
                    results[metric_name] = float("nan")
            elif metric_name in self.custom_metric_funcs:
                results[metric_name] = self.custom_metric_funcs[metric_name](
                    golds_filtered, preds_filtered, probs_filtered
                )
            else:
                logger.warning("Unknown metric: %s. Skipping.", metric_name)

        return results
