"""Generative label model for combining noisy labeling function outputs.

The LabelModel learns the accuracy parameters of each labeling function
by analyzing agreements and disagreements in the label matrix. It uses a
matrix completion approach to estimate P(LF_i = l | Y = y), then applies
these estimates to produce probabilistic labels P(Y | LFs) for each
data point.

Reference: snorkel/labeling/model/label_model.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.labeling.core import ABSTAIN
from src.utils.core import probs_to_preds

logger = logging.getLogger(__name__)


@dataclass
class LabelModelConfig:
    """Configuration for the LabelModel.

    Attributes:
        n_epochs: Number of training epochs.
        lr: Learning rate.
        l2: L2 regularization weight.
        optimizer: Optimizer name (sgd, adam, adamax).
        lr_scheduler: Learning rate schedule (constant, linear, exponential, step).
        prec_init: Initial precision estimate for LFs.
        seed: Random seed. If None, non-deterministic.
        mu_eps: If set, clamp mu to [mu_eps, 1-mu_eps].
    """

    n_epochs: int = 100
    lr: float = 0.01
    l2: float = 0.0
    optimizer: str = "sgd"
    lr_scheduler: str = "constant"
    prec_init: float = 0.7
    seed: Optional[int] = None
    mu_eps: Optional[float] = None


class LabelModel(nn.Module):
    """Generative model that combines labeling function outputs into
    probabilistic labels.

    The model learns conditional probabilities P(LF_j = l | Y = y) for
    each labeling function, then uses these to compute the posterior
    P(Y | LF_1, ..., LF_m) for each data point.

    Args:
        cardinality: Number of label classes. Defaults to 2 (binary).
        **kwargs: Override LabelModelConfig defaults.

    Example::

        label_model = LabelModel(cardinality=2)
        label_model.fit(L_train, n_epochs=200, lr=0.01)
        probs = label_model.predict_proba(L_train)
    """

    def __init__(self, cardinality: int = 2, **kwargs: Any) -> None:
        super().__init__()
        self.cardinality = cardinality
        self.config = LabelModelConfig(**{
            k: v for k, v in kwargs.items() if hasattr(LabelModelConfig, k)
        })

    def fit(
        self,
        L_train: np.ndarray,
        Y_dev: Optional[np.ndarray] = None,
        class_balance: Optional[List[float]] = None,
        progress_bar: bool = True,
        **kwargs: Any,
    ) -> None:
        """Train the label model on a label matrix.

        Learns the conditional probability parameters mu such that
        mu[j*k + l, y] ~ P(LF_j = l | Y = y) by optimizing a
        matrix-completion objective on the observed overlap statistics.

        Args:
            L_train: Label matrix of shape [n, m] with values in
                {-1, 0, ..., k-1}.
            Y_dev: Optional gold development labels of shape [n_dev]
                for monitoring training progress.
            class_balance: Optional prior class distribution of length k.
                If None, assumes uniform.
            progress_bar: Show a tqdm progress bar during training.
            **kwargs: Override LabelModelConfig values for this call.
        """
        # Merge kwargs into config
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
            np.random.seed(self.config.seed)

        self.n, self.m = L_train.shape
        k = self.cardinality

        # Set class balance prior
        if class_balance is not None:
            self.p = np.array(class_balance, dtype=np.float32)
        else:
            self.p = np.full(k, 1.0 / k, dtype=np.float32)

        # Create one-hot indicator matrix: L_ind[i, j*k + l] = 1 if L[i,j] == l
        d = self.m * k
        L_ind = np.zeros((self.n, d), dtype=np.float32)
        for j in range(self.m):
            for l in range(k):
                L_ind[:, j * k + l] = (L_train[:, j] == l).astype(np.float32)

        # Compute observed overlap matrix O = (1/n) * L_ind^T @ L_ind
        O = L_ind.T @ L_ind / self.n

        # Initialize mu: conditional probability parameters
        # mu[j*k + l, y] ~ P(LF_j = l | Y = y)
        mu_init = np.full((d, k), 1.0 / k, dtype=np.float32)
        for j in range(self.m):
            for y in range(k):
                # Set diagonal (correct label) to prec_init
                mu_init[j * k + y, y] = self.config.prec_init
                # Distribute remainder uniformly among other labels
                remainder = 1.0 - self.config.prec_init
                for l in range(k):
                    if l != y:
                        mu_init[j * k + l, y] = remainder / (k - 1)

        # Convert to torch tensors for optimization
        self.mu = nn.Parameter(torch.tensor(mu_init))
        O_tensor = torch.tensor(O)
        P_tensor = torch.tensor(np.diag(self.p))

        # Set up optimizer
        optimizer_cls = {
            "sgd": optim.SGD,
            "adam": optim.Adam,
            "adamax": optim.Adamax,
        }.get(self.config.optimizer.lower(), optim.SGD)
        optimizer = optimizer_cls([self.mu], lr=self.config.lr)

        # Set up LR scheduler
        scheduler = None
        if self.config.lr_scheduler == "exponential":
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
        elif self.config.lr_scheduler == "step":
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

        # Training loop
        epochs = range(self.config.n_epochs)
        if progress_bar:
            epochs = tqdm(epochs, desc="Training LabelModel")

        for epoch in epochs:
            optimizer.zero_grad()

            # Loss: ||O - mu @ P @ mu^T||_F^2 + l2 * ||mu||_F^2
            mu_P = self.mu @ P_tensor
            O_hat = mu_P @ self.mu.T
            loss = torch.norm(O_tensor - O_hat, p="fro") ** 2

            if self.config.l2 > 0:
                loss += self.config.l2 * torch.norm(self.mu, p="fro") ** 2

            loss.backward()
            optimizer.step()

            # Clamp mu values
            if self.config.mu_eps is not None:
                with torch.no_grad():
                    self.mu.clamp_(self.config.mu_eps, 1.0 - self.config.mu_eps)

            if scheduler is not None:
                scheduler.step()

            if isinstance(epochs, tqdm):
                epochs.set_postfix(loss=f"{loss.item():.4f}")

        logger.info(
            "Label model training complete. Final loss: %.6f", loss.item()
        )

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        """Generate probabilistic labels from a label matrix.

        Computes P(Y | LF_1, ..., LF_m) for each data point using the
        learned conditional probabilities.

        Args:
            L: Label matrix of shape [n, m].

        Returns:
            Probability matrix of shape [n, k] where each row sums to 1.
        """
        n = L.shape[0]
        k = self.cardinality

        mu_np = self.mu.detach().cpu().numpy()

        probs = np.zeros((n, k), dtype=np.float64)
        for i in range(n):
            log_probs = np.log(self.p + 1e-10)
            for j in range(self.m):
                if L[i, j] == ABSTAIN:
                    continue
                label = int(L[i, j])
                for y in range(k):
                    mu_val = mu_np[j * k + label, y]
                    log_probs[y] += np.log(max(mu_val, 1e-10))

            # Normalize via softmax for numerical stability
            log_probs -= np.max(log_probs)
            probs[i] = np.exp(log_probs)
            probs[i] /= probs[i].sum()

        return probs

    def predict(
        self,
        L: np.ndarray,
        return_probs: bool = False,
        tie_break_policy: str = "abstain",
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generate hard label predictions from a label matrix.

        Args:
            L: Label matrix of shape [n, m].
            return_probs: If True, also return the probability matrix.
            tie_break_policy: How to handle ties. One of "abstain",
                "random", or "true-random".

        Returns:
            Integer predictions of shape [n]. If return_probs is True,
            returns (predictions, probabilities).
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
        """Score label model predictions against gold labels.

        Args:
            L: Label matrix of shape [n, m].
            Y: Gold labels of shape [n].
            metrics: List of metric names. Defaults to ["accuracy"].
            tie_break_policy: Tie-breaking strategy for predictions.

        Returns:
            Dictionary mapping metric names to float scores.
        """
        from src.analysis.scorer import Scorer

        if metrics is None:
            metrics = ["accuracy"]

        preds, probs = self.predict(
            L, return_probs=True, tie_break_policy=tie_break_policy
        )
        scorer = Scorer(metrics=metrics)
        return scorer.score(golds=Y, preds=preds, probs=probs)

    def get_weights(self) -> np.ndarray:
        """Return estimated LF accuracy weights.

        Returns:
            Array of shape [m] with accuracy weight per LF.
        """
        mu_np = self.mu.detach().cpu().numpy()
        k = self.cardinality
        weights = np.zeros(self.m)
        for j in range(self.m):
            # Average diagonal accuracy across classes
            acc = 0.0
            for y in range(k):
                acc += mu_np[j * k + y, y]
            weights[j] = acc / k
        return weights
