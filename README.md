# Snorkel Weak Supervision Pipeline

> Programmatic data labeling using heuristic labeling functions and a generative label model to produce high-quality probabilistic training labels without manual annotation.

## Overview

### What is this?

This pipeline lets you label training data programmatically instead of by hand. You write simple Python functions that express labeling heuristics — keyword patterns, regular expressions, rules from domain knowledge — and the system automatically learns how accurate each heuristic is, then combines their noisy outputs into clean probabilistic labels suitable for training any downstream model.

### Why use this?

Manual data labeling is expensive, slow, and doesn't scale. If you have domain experts who can describe patterns like "texts containing 'urgent' are usually positive" as simple rules, this pipeline turns those rules into a complete labeled dataset. The label model learns which rules are reliable and which are noisy, weighting them accordingly — no manual labels required (though a small dev set helps with evaluation).

### When to use this?

Use this pipeline when:
- You have unlabeled data and domain knowledge you can express as rules
- Manual labeling is too expensive or slow for your dataset size
- You can identify noisy signals (keywords, regex, heuristics, distant supervision) that correlate with your target labels
- You want probabilistic (soft) labels for noise-aware model training

**Example use cases:**
- Sentiment classification using keyword and pattern heuristics
- Spam detection using sender patterns, keyword lists, and URL rules
- Medical text classification using terminology dictionaries and clinical rules
- Content moderation using regex patterns and keyword blocklists

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.9+ (CPU is sufficient for the label model)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-snorkel-team-snorkel-weak-supervision-pipeline.git
cd workflow-snorkel-team-snorkel-weak-supervision-pipeline
pip install -r requirements.txt
```

### Basic Usage

Run the full pipeline with built-in demo data:

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

Run with your own data (CSV with a `text` column):

```bash
python scripts/run_pipeline.py --config config/default.yaml --data path/to/your_data.csv
```

---

## Project Structure

```
workflow-snorkel-team-snorkel-weak-supervision-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Pipeline configuration (epochs, lr, metrics)
├── src/
│   ├── __init__.py
│   ├── labeling/               # Labeling function definition & application
│   │   ├── __init__.py
│   │   ├── core.py             # LabelingFunction class, @labeling_function decorator
│   │   ├── applier.py          # PandasLFApplier — runs LFs over a DataFrame
│   │   └── analysis.py         # LFAnalysis — coverage, overlap, conflict stats
│   ├── model/                  # Label model and baselines
│   │   ├── __init__.py
│   │   ├── label_model.py      # LabelModel — generative model combining LF votes
│   │   └── baselines.py        # MajorityLabelVoter, RandomVoter baselines
│   ├── analysis/               # Evaluation
│   │   ├── __init__.py
│   │   └── scorer.py           # Scorer — multi-metric evaluation
│   └── utils/                  # Shared utilities
│       ├── __init__.py
│       └── core.py             # probs_to_preds, filter_unlabeled_dataframe
├── scripts/
│   ├── run_pipeline.py         # Full pipeline entry point
│   ├── evaluate.py             # Evaluate a saved model against gold labels
│   └── analyze_lfs.py          # Analyze LF quality from a saved label matrix
└── tests/
    └── test_pipeline.py        # Unit tests for all pipeline components
```

**Why this structure?** The pipeline follows a clear separation of concerns matching the Snorkel weak supervision paradigm: `labeling/` handles LF definition and application, `model/` contains the generative label model, and `analysis/` handles evaluation. Scripts in `scripts/` provide CLI entry points for each stage. This mirrors how practitioners think about the workflow: define → apply → analyze → train → predict → evaluate.

---

## Configuration

All pipeline parameters are controlled via YAML configuration files. See `config/default.yaml` for the full set of options.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `label_model.cardinality` | Number of label classes (2 = binary) | `2` |
| `label_model.n_epochs` | Training epochs for the label model | `100` |
| `label_model.lr` | Learning rate | `0.01` |
| `label_model.l2` | L2 regularization weight | `0.0` |
| `label_model.optimizer` | Optimizer: `sgd`, `adam`, `adamax` | `"sgd"` |
| `label_model.prec_init` | Prior on LF precision | `0.7` |
| `evaluation.metrics` | Metrics to compute | `["accuracy", "f1"]` |
| `evaluation.tie_break_policy` | Tie-breaking: `abstain`, `random` | `"abstain"` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline consists of six steps:

#### 1. Define Labeling Functions

Write Python functions that encode labeling heuristics. Each function takes a data point and returns a class label or `ABSTAIN` (-1):

```python
from src.labeling.core import labeling_function, ABSTAIN

@labeling_function()
def lf_keyword_positive(x):
    if "excellent" in x.text.lower():
        return 1  # Positive
    return ABSTAIN

@labeling_function()
def lf_keyword_negative(x):
    if "terrible" in x.text.lower():
        return 0  # Negative
    return ABSTAIN
```

#### 2. Apply Labeling Functions

Execute all LFs across the dataset to produce a label matrix:

```python
from src.labeling.applier import PandasLFApplier

lfs = [lf_keyword_positive, lf_keyword_negative]
applier = PandasLFApplier(lfs=lfs)
L_train = applier.apply(df_train)
# L_train.shape == (n_examples, n_lfs)
```

#### 3. Analyze LF Quality

Inspect coverage, overlap, and conflict statistics:

```python
from src.labeling.analysis import LFAnalysis

analysis = LFAnalysis(L=L_train, lfs=lfs)
print(f"Coverage: {analysis.label_coverage():.2f}")
print(analysis.lf_summary(Y=Y_dev))
```

#### 4. Train the Label Model

The label model learns LF accuracies from their agreement patterns:

```python
from src.model.label_model import LabelModel

label_model = LabelModel(cardinality=2)
label_model.fit(L_train, n_epochs=100, lr=0.01, seed=42)
```

#### 5. Generate Probabilistic Labels

Produce soft labels for each data point:

```python
probs = label_model.predict_proba(L_train)  # shape: [n, 2]
preds = label_model.predict(L_train)         # shape: [n]
```

#### 6. Evaluate Label Quality

Compare against gold labels and baselines:

```python
from src.model.baselines import MajorityLabelVoter

lm_scores = label_model.score(L_train, Y_gold, metrics=["accuracy", "f1"])
mv_scores = MajorityLabelVoter(cardinality=2).score(L_train, Y_gold, metrics=["accuracy", "f1"])
```

### Advanced Options

**Custom resources for LFs:**

```python
from src.labeling.core import LabelingFunction

word_list = {"urgent", "asap", "critical"}
lf = LabelingFunction(
    name="lf_urgent_words",
    f=lambda x, words: 1 if any(w in x.text for w in words) else ABSTAIN,
    resources={"words": word_list},
)
```

**Fault-tolerant application:**

```python
L_train, meta = applier.apply(df, fault_tolerant=True, return_meta=True)
print(meta.faults)  # {lf_name: error_count, ...}
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project uses type hints throughout. Run type checking with:

```bash
pip install mypy
mypy src/
```

---

## References

- [Snorkel](https://github.com/snorkel-team/snorkel) — Original implementation
- [Snorkel Documentation](https://snorkel.readthedocs.io) — Official docs
- [Data Programming: Creating Large Training Sets, Quickly](https://arxiv.org/abs/1605.07723) — Foundational paper
- [Training Complex Models with Multi-Task Weak Supervision](https://arxiv.org/abs/1810.02840) — Label model theory

---

## License

This project is provided for educational and reference purposes. See the [Snorkel repository](https://github.com/snorkel-team/snorkel) for the original Apache 2.0 licensed implementation.
