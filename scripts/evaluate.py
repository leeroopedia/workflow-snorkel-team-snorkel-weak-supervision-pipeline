#!/usr/bin/env python3
"""Evaluate a trained label model against gold labels.

Loads a saved label model and label matrix, computes predictions,
and scores against gold labels.

Usage:
    python scripts/evaluate.py --model outputs/label_model.pt --labels outputs/label_matrix.npy --gold data/gold.csv
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.label_model import LabelModel
from src.model.baselines import MajorityLabelVoter
from src.analysis.scorer import Scorer
from src.utils.core import probs_to_preds

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved label model (.pt file).",
    )
    parser.add_argument(
        "--labels",
        type=str,
        required=True,
        help="Path to label matrix (.npy file).",
    )
    parser.add_argument(
        "--gold",
        type=str,
        required=True,
        help="Path to CSV file with a 'label' column of gold labels.",
    )
    parser.add_argument(
        "--cardinality",
        type=int,
        default=2,
        help="Number of label classes.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["accuracy", "f1", "precision", "recall"],
        help="Metrics to compute.",
    )
    parser.add_argument(
        "--tie-break-policy",
        type=str,
        default="abstain",
        choices=["abstain", "random", "true-random"],
        help="Tie-breaking strategy for predictions.",
    )
    args = parser.parse_args()

    # Load data
    logger.info("Loading label matrix from %s", args.labels)
    L = np.load(args.labels)
    logger.info("Label matrix shape: %s", L.shape)

    logger.info("Loading gold labels from %s", args.gold)
    gold_df = pd.read_csv(args.gold)
    Y_gold = gold_df["label"].values

    # Load label model
    logger.info("Loading label model from %s", args.model)
    label_model = LabelModel(cardinality=args.cardinality)
    n, m = L.shape
    label_model.n = n
    label_model.m = m
    label_model.p = np.full(args.cardinality, 1.0 / args.cardinality, dtype=np.float32)

    # Initialize mu parameter so we can load state dict
    k = args.cardinality
    d = m * k
    label_model.mu = torch.nn.Parameter(torch.zeros(d, k))
    label_model.load_state_dict(torch.load(args.model, weights_only=True))

    # Evaluate label model
    logger.info("Evaluating Label Model...")
    lm_scores = label_model.score(
        L, Y_gold, metrics=args.metrics, tie_break_policy=args.tie_break_policy
    )

    # Evaluate majority vote baseline
    logger.info("Evaluating Majority Vote baseline...")
    majority_voter = MajorityLabelVoter(cardinality=args.cardinality)
    mv_scores = majority_voter.score(
        L, Y_gold, metrics=args.metrics, tie_break_policy=args.tie_break_policy
    )

    # Print results
    logger.info("=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)
    header = f"{'Metric':<25} {'LabelModel':>12} {'MajorityVote':>12}"
    logger.info(header)
    logger.info("-" * 50)
    for metric in args.metrics:
        lm_val = lm_scores.get(metric, float("nan"))
        mv_val = mv_scores.get(metric, float("nan"))
        logger.info(f"{metric:<25} {lm_val:>12.4f} {mv_val:>12.4f}")


if __name__ == "__main__":
    main()
