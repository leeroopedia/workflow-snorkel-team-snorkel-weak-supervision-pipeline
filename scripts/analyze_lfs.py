#!/usr/bin/env python3
"""Analyze labeling function quality from a saved label matrix.

Loads a label matrix and computes coverage, overlap, conflict, and
empirical accuracy statistics for each labeling function.

Usage:
    python scripts/analyze_lfs.py --labels outputs/label_matrix.npy
    python scripts/analyze_lfs.py --labels outputs/label_matrix.npy --gold data/gold.csv
    python scripts/analyze_lfs.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labeling.analysis import LFAnalysis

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
        "--labels",
        type=str,
        required=True,
        help="Path to label matrix (.npy file).",
    )
    parser.add_argument(
        "--gold",
        type=str,
        default=None,
        help="Optional path to CSV with 'label' column for empirical accuracy.",
    )
    args = parser.parse_args()

    logger.info("Loading label matrix from %s", args.labels)
    L = np.load(args.labels)
    logger.info("Label matrix shape: %s", L.shape)

    Y_gold = None
    if args.gold:
        logger.info("Loading gold labels from %s", args.gold)
        gold_df = pd.read_csv(args.gold)
        Y_gold = gold_df["label"].values

    analysis = LFAnalysis(L=L)

    logger.info("=" * 50)
    logger.info("Aggregate Statistics")
    logger.info("=" * 50)
    logger.info("Label coverage:  %.4f", analysis.label_coverage())
    logger.info("Label overlap:   %.4f", analysis.label_overlap())
    logger.info("Label conflict:  %.4f", analysis.label_conflict())

    logger.info("")
    logger.info("=" * 50)
    logger.info("Per-LF Summary")
    logger.info("=" * 50)
    summary = analysis.lf_summary(Y=Y_gold)
    print(summary.to_string())


if __name__ == "__main__":
    main()
