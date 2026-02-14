"""Tests for the weak supervision pipeline components."""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labeling.core import ABSTAIN, LabelingFunction, labeling_function
from src.labeling.applier import PandasLFApplier
from src.labeling.analysis import LFAnalysis
from src.model.label_model import LabelModel
from src.model.baselines import MajorityLabelVoter
from src.analysis.scorer import Scorer
from src.utils.core import probs_to_preds, filter_unlabeled_dataframe


# ---- Fixtures ----

@labeling_function()
def lf_positive(x):
    return 1 if "good" in x.text.lower() else ABSTAIN


@labeling_function()
def lf_negative(x):
    return 0 if "bad" in x.text.lower() else ABSTAIN


@labeling_function()
def lf_always_abstain(x):
    return ABSTAIN


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "text": [
            "This is good",
            "This is bad",
            "This is good and bad",
            "Nothing here",
            "Very good indeed",
        ],
        "label": [1, 0, 1, 0, 1],
    })


@pytest.fixture
def sample_lfs():
    return [lf_positive, lf_negative, lf_always_abstain]


@pytest.fixture
def sample_L(sample_df, sample_lfs):
    applier = PandasLFApplier(lfs=sample_lfs)
    return applier.apply(sample_df, progress_bar=False)


# ---- LabelingFunction tests ----

class TestLabelingFunction:
    def test_basic_call(self, sample_df):
        row = sample_df.iloc[0]
        assert lf_positive(row) == 1

    def test_abstain(self, sample_df):
        row = sample_df.iloc[3]  # "Nothing here"
        assert lf_positive(row) == ABSTAIN

    def test_decorator_name(self):
        assert lf_positive.name == "lf_positive"
        assert lf_negative.name == "lf_negative"

    def test_custom_name(self):
        @labeling_function(name="my_custom_lf")
        def some_func(x):
            return ABSTAIN
        assert some_func.name == "my_custom_lf"

    def test_resources(self):
        keywords = {"good", "great"}
        lf = LabelingFunction(
            name="resource_lf",
            f=lambda x, kw: 1 if any(w in x.text for w in kw) else ABSTAIN,
            resources={"kw": keywords},
        )
        row = pd.Series({"text": "this is great"})
        assert lf(row) == 1


# ---- Applier tests ----

class TestPandasLFApplier:
    def test_shape(self, sample_L, sample_df, sample_lfs):
        assert sample_L.shape == (len(sample_df), len(sample_lfs))

    def test_values(self, sample_L):
        # "This is good" -> lf_positive=1, lf_negative=ABSTAIN, always_abstain=ABSTAIN
        assert sample_L[0, 0] == 1
        assert sample_L[0, 1] == ABSTAIN
        assert sample_L[0, 2] == ABSTAIN

    def test_fault_tolerant(self, sample_df):
        def bad_lf(x):
            raise ValueError("broken")

        lfs = [LabelingFunction(name="bad", f=bad_lf)]
        applier = PandasLFApplier(lfs=lfs)
        L, meta = applier.apply(sample_df, progress_bar=False, fault_tolerant=True, return_meta=True)
        assert (L == ABSTAIN).all()
        assert meta.faults["bad"] == len(sample_df)


# ---- Analysis tests ----

class TestLFAnalysis:
    def test_coverage(self, sample_L, sample_lfs):
        analysis = LFAnalysis(L=sample_L, lfs=sample_lfs)
        cov = analysis.label_coverage()
        assert 0.0 <= cov <= 1.0
        # 4 out of 5 examples have at least one label
        assert cov == 0.8

    def test_lf_coverages(self, sample_L, sample_lfs):
        analysis = LFAnalysis(L=sample_L, lfs=sample_lfs)
        covs = analysis.lf_coverages()
        assert len(covs) == len(sample_lfs)
        assert covs[2] == 0.0  # always_abstain has zero coverage

    def test_summary(self, sample_L, sample_lfs, sample_df):
        analysis = LFAnalysis(L=sample_L, lfs=sample_lfs)
        summary = analysis.lf_summary(Y=sample_df["label"].values)
        assert "Coverage" in summary.columns
        assert "Emp. Acc." in summary.columns
        assert len(summary) == len(sample_lfs)


# ---- LabelModel tests ----

class TestLabelModel:
    def test_fit_and_predict(self, sample_L):
        model = LabelModel(cardinality=2)
        model.fit(sample_L, n_epochs=10, seed=42, progress_bar=False)
        probs = model.predict_proba(sample_L)
        assert probs.shape == (sample_L.shape[0], 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_hard(self, sample_L):
        model = LabelModel(cardinality=2)
        model.fit(sample_L, n_epochs=10, seed=42, progress_bar=False)
        preds = model.predict(sample_L, tie_break_policy="random")
        assert preds.shape == (sample_L.shape[0],)

    def test_get_weights(self, sample_L):
        model = LabelModel(cardinality=2)
        model.fit(sample_L, n_epochs=10, seed=42, progress_bar=False)
        weights = model.get_weights()
        assert weights.shape == (sample_L.shape[1],)


# ---- Baselines tests ----

class TestMajorityLabelVoter:
    def test_predict_proba(self, sample_L):
        voter = MajorityLabelVoter(cardinality=2)
        probs = voter.predict_proba(sample_L)
        assert probs.shape == (sample_L.shape[0], 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


# ---- Scorer tests ----

class TestScorer:
    def test_accuracy(self):
        golds = np.array([0, 1, 1, 0])
        preds = np.array([0, 1, 0, 0])
        scorer = Scorer(metrics=["accuracy"])
        result = scorer.score(golds=golds, preds=preds)
        assert result["accuracy"] == 0.75

    def test_with_abstains(self):
        golds = np.array([0, 1, 1, 0])
        preds = np.array([0, ABSTAIN, 1, 0])
        scorer = Scorer(metrics=["accuracy"])
        result = scorer.score(golds=golds, preds=preds)
        # 3 non-abstain predictions, all correct
        assert result["accuracy"] == 1.0
        assert result["coverage"] == 0.75


# ---- Utility tests ----

class TestUtils:
    def test_probs_to_preds(self):
        probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.5, 0.5]])
        preds = probs_to_preds(probs, tie_break_policy="abstain")
        assert preds[0] == 0
        assert preds[1] == 1
        assert preds[2] == ABSTAIN  # Tie → abstain

    def test_filter_unlabeled(self):
        df = pd.DataFrame({"text": ["a", "b", "c"]})
        y = np.array([[0.5, 0.5], [0.8, 0.2], [0.3, 0.7]])
        L = np.array([[-1, -1], [1, -1], [0, 1]])
        df_f, y_f = filter_unlabeled_dataframe(df, y, L)
        assert len(df_f) == 2  # First row (all abstain) is filtered
        assert y_f.shape[0] == 2
