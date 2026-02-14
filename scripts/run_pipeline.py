#!/usr/bin/env python3
"""Run the full Snorkel weak supervision pipeline.

Executes all six pipeline steps: define LFs, apply them, analyze quality,
train the label model, generate probabilistic labels, and evaluate.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config config/default.yaml --data path/to/data.csv
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labeling.core import ABSTAIN, LabelingFunction, labeling_function
from src.labeling.applier import PandasLFApplier
from src.labeling.analysis import LFAnalysis
from src.model.label_model import LabelModel
from src.model.baselines import MajorityLabelVoter
from src.analysis.scorer import Scorer
from src.utils.core import probs_to_preds, filter_unlabeled_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Define labeling functions
# ---------------------------------------------------------------------------
# These are example LFs for a binary text sentiment classification task.
# Replace these with domain-specific labeling functions for your use case.

@labeling_function()
def lf_contains_positive(x: pd.Series) -> int:
    """Label as positive if text contains strong positive words."""
    positive_words = {"great", "excellent", "amazing", "wonderful", "fantastic", "love"}
    text = x.text.lower() if hasattr(x, "text") else ""
    if any(word in text for word in positive_words):
        return 1
    return ABSTAIN


@labeling_function()
def lf_contains_negative(x: pd.Series) -> int:
    """Label as negative if text contains strong negative words."""
    negative_words = {"terrible", "horrible", "awful", "worst", "hate", "disgusting"}
    text = x.text.lower() if hasattr(x, "text") else ""
    if any(word in text for word in negative_words):
        return 0
    return ABSTAIN


@labeling_function()
def lf_short_positive(x: pd.Series) -> int:
    """Short texts with exclamation marks are often positive."""
    text = x.text if hasattr(x, "text") else ""
    if len(text) < 50 and "!" in text:
        return 1
    return ABSTAIN


@labeling_function()
def lf_all_caps_negative(x: pd.Series) -> int:
    """Texts with excessive capitalization are often negative."""
    text = x.text if hasattr(x, "text") else ""
    words = text.split()
    if len(words) > 3:
        caps_ratio = sum(1 for w in words if w.isupper()) / len(words)
        if caps_ratio > 0.5:
            return 0
    return ABSTAIN


@labeling_function()
def lf_question_abstain(x: pd.Series) -> int:
    """Questions are ambiguous — abstain."""
    text = x.text if hasattr(x, "text") else ""
    if text.strip().endswith("?"):
        return ABSTAIN
    return ABSTAIN


def get_labeling_functions() -> list:
    """Return the list of labeling functions for this pipeline."""
    return [
        lf_contains_positive,
        lf_contains_negative,
        lf_short_positive,
        lf_all_caps_negative,
        lf_question_abstain,
    ]


def generate_demo_data(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic demo data for the pipeline.

    Creates a simple text classification dataset with binary sentiment
    labels. This is for demonstration purposes only.

    Args:
        n_samples: Number of samples to generate.
        seed: Random seed.

    Returns:
        DataFrame with 'text' and 'label' columns.
    """
    rng = np.random.RandomState(seed)
    positive_templates = [
        "This is a great product!",
        "I love this, it's amazing!",
        "Excellent quality, wonderful experience.",
        "Fantastic service, highly recommend!",
        "This is wonderful, absolutely love it!",
        "Amazing results, very happy!",
        "Great value for money.",
        "Love the design!",
    ]
    negative_templates = [
        "This is terrible, worst purchase ever.",
        "Horrible experience, I hate it.",
        "Awful quality, very disappointed.",
        "The worst product I have ever used.",
        "Disgusting, would not recommend.",
        "Terrible customer service.",
        "Horrible, DO NOT BUY THIS ITEM.",
        "THE WORST EXPERIENCE EVER HAD.",
    ]
    neutral_templates = [
        "The product arrived on time.",
        "It works as described.",
        "Average quality, nothing special.",
        "Is this available in other colors?",
        "I received the package today.",
        "Standard shipping took five days.",
    ]

    texts = []
    labels = []
    for _ in range(n_samples):
        r = rng.random()
        if r < 0.4:
            texts.append(rng.choice(positive_templates))
            labels.append(1)
        elif r < 0.8:
            texts.append(rng.choice(negative_templates))
            labels.append(0)
        else:
            texts.append(rng.choice(neutral_templates))
            labels.append(rng.choice([0, 1]))

    return pd.DataFrame({"text": texts, "label": labels})


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the pipeline configuration YAML file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to input CSV with 'text' and optionally 'label' columns. "
             "If not provided, synthetic demo data is generated.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for saving outputs (overrides config).",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    output_dir = args.output_dir or config.get("output", {}).get("dir", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Snorkel Weak Supervision Pipeline")
    logger.info("=" * 60)

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------
    if args.data:
        logger.info("Loading data from %s", args.data)
        df = pd.read_csv(args.data)
    else:
        logger.info("No data path provided. Generating demo data...")
        df = generate_demo_data()

    has_gold = "label" in df.columns
    if has_gold:
        Y_gold = df["label"].values
        logger.info("Gold labels available (%d examples)", len(Y_gold))
    else:
        Y_gold = None
        logger.info("No gold labels found in data.")

    logger.info("Dataset: %d examples", len(df))

    # ---------------------------------------------------------------
    # Step 1: Define labeling functions
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 1: Defining labeling functions")
    lfs = get_labeling_functions()
    logger.info("Defined %d labeling functions: %s", len(lfs), [lf.name for lf in lfs])

    # ---------------------------------------------------------------
    # Step 2: Apply labeling functions
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 2: Applying labeling functions to dataset")
    applier_cfg = config.get("applier", {})
    applier = PandasLFApplier(lfs=lfs)
    L_train = applier.apply(
        df,
        progress_bar=applier_cfg.get("progress_bar", True),
        fault_tolerant=applier_cfg.get("fault_tolerant", False),
    )
    logger.info("Label matrix shape: %s", L_train.shape)

    if config.get("output", {}).get("save_label_matrix", False):
        path = os.path.join(output_dir, "label_matrix.npy")
        np.save(path, L_train)
        logger.info("Saved label matrix to %s", path)

    # ---------------------------------------------------------------
    # Step 3: Analyze LF quality
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 3: Analyzing labeling function quality")
    analysis = LFAnalysis(L=L_train, lfs=lfs)

    logger.info("Label coverage: %.3f", analysis.label_coverage())
    logger.info("Label overlap:  %.3f", analysis.label_overlap())
    logger.info("Label conflict: %.3f", analysis.label_conflict())

    summary = analysis.lf_summary(Y=Y_gold)
    logger.info("LF Summary:\n%s", summary.to_string())

    # ---------------------------------------------------------------
    # Step 4: Train the label model
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 4: Training the label model")
    lm_cfg = config.get("label_model", {})
    label_model = LabelModel(cardinality=lm_cfg.get("cardinality", 2))
    label_model.fit(
        L_train,
        Y_dev=Y_gold,
        n_epochs=lm_cfg.get("n_epochs", 100),
        lr=lm_cfg.get("lr", 0.01),
        l2=lm_cfg.get("l2", 0.0),
        optimizer=lm_cfg.get("optimizer", "sgd"),
        lr_scheduler=lm_cfg.get("lr_scheduler", "constant"),
        prec_init=lm_cfg.get("prec_init", 0.7),
        seed=lm_cfg.get("seed", 42),
    )

    # ---------------------------------------------------------------
    # Step 5: Generate probabilistic labels
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 5: Generating probabilistic labels")
    probs = label_model.predict_proba(L_train)
    logger.info("Probabilistic labels shape: %s", probs.shape)

    eval_cfg = config.get("evaluation", {})
    tie_break = eval_cfg.get("tie_break_policy", "abstain")
    preds = probs_to_preds(probs, tie_break_policy=tie_break)
    logger.info(
        "Prediction distribution: %s",
        {int(k): int(v) for k, v in zip(*np.unique(preds, return_counts=True))},
    )

    # Filter unlabeled data points
    df_labeled, probs_labeled = filter_unlabeled_dataframe(df, probs, L_train)
    logger.info("After filtering unlabeled: %d examples", len(df_labeled))

    if config.get("output", {}).get("save_probs", False):
        path = os.path.join(output_dir, "probabilistic_labels.npy")
        np.save(path, probs)
        logger.info("Saved probabilistic labels to %s", path)

    # ---------------------------------------------------------------
    # Step 6: Evaluate label quality
    # ---------------------------------------------------------------
    logger.info("-" * 40)
    logger.info("Step 6: Evaluating label quality")

    if Y_gold is not None:
        metrics = eval_cfg.get("metrics", ["accuracy", "f1"])

        # Label model evaluation
        lm_scores = label_model.score(L_train, Y_gold, metrics=metrics, tie_break_policy=tie_break)
        logger.info("Label Model scores: %s", lm_scores)

        # Baseline: Majority vote
        majority_voter = MajorityLabelVoter(cardinality=lm_cfg.get("cardinality", 2))
        mv_scores = majority_voter.score(L_train, Y_gold, metrics=metrics, tie_break_policy=tie_break)
        logger.info("Majority Vote scores: %s", mv_scores)

        # Summary comparison
        logger.info("-" * 40)
        logger.info("Evaluation Summary:")
        for metric in metrics:
            lm_val = lm_scores.get(metric, float("nan"))
            mv_val = mv_scores.get(metric, float("nan"))
            logger.info(
                "  %-20s  LabelModel: %.4f  |  MajorityVote: %.4f",
                metric, lm_val, mv_val,
            )
    else:
        logger.info("No gold labels available. Skipping evaluation.")

    # ---------------------------------------------------------------
    # Save model
    # ---------------------------------------------------------------
    if config.get("output", {}).get("save_model", False):
        import torch
        path = os.path.join(output_dir, "label_model.pt")
        torch.save(label_model.state_dict(), path)
        logger.info("Saved label model to %s", path)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
