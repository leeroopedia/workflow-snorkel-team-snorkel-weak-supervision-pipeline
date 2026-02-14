"""Labeling function appliers that execute LFs across a dataset.

The PandasLFApplier applies a list of LabelingFunction objects to every
row in a pandas DataFrame, producing a label matrix L of shape
[n_examples, n_lfs].

Reference: snorkel/labeling/apply/pandas.py, snorkel/labeling/apply/core.py
"""

from __future__ import annotations

import logging
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.labeling.core import ABSTAIN, LabelingFunction

logger = logging.getLogger(__name__)


class ApplierMetadata(NamedTuple):
    """Metadata from fault-tolerant LF application.

    Attributes:
        faults: Mapping from LF name to the number of faults encountered.
    """

    faults: Dict[str, int]


class PandasLFApplier:
    """Applies labeling functions to a pandas DataFrame.

    Executes each LF on every row of the DataFrame, producing a label
    matrix where entry L[i, j] is the label that LF j assigned to
    example i, or ABSTAIN (-1) if the LF abstained.

    Args:
        lfs: List of LabelingFunction objects to apply.

    Example::

        applier = PandasLFApplier(lfs=[lf1, lf2, lf3])
        L_train = applier.apply(df_train)
        # L_train.shape == (len(df_train), 3)
    """

    def __init__(self, lfs: List[LabelingFunction]) -> None:
        self.lfs = lfs

    def apply(
        self,
        df: pd.DataFrame,
        progress_bar: bool = True,
        fault_tolerant: bool = False,
        return_meta: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, ApplierMetadata]]:
        """Apply all labeling functions to every row in the DataFrame.

        Args:
            df: Input data as a pandas DataFrame. Each row is a data point.
            progress_bar: Whether to display a tqdm progress bar.
            fault_tolerant: If True, catch exceptions from LFs and record
                them as ABSTAIN. If False (default), exceptions propagate.
            return_meta: If True, also return an ApplierMetadata with fault
                counts per LF.

        Returns:
            Label matrix L as a numpy array of shape [n_examples, n_lfs]
            with values in {-1, 0, 1, ..., k-1}. If return_meta is True,
            returns a tuple of (L, ApplierMetadata).
        """
        n = len(df)
        m = len(self.lfs)
        L = np.full((n, m), ABSTAIN, dtype=np.int64)
        faults: Dict[str, int] = {lf.name: 0 for lf in self.lfs}

        rows = tqdm(df.iterrows(), total=n, disable=not progress_bar, desc="Applying LFs")

        for i, (_, row) in enumerate(rows):
            for j, lf in enumerate(self.lfs):
                try:
                    L[i, j] = lf(row)
                except Exception:
                    if fault_tolerant:
                        faults[lf.name] += 1
                        L[i, j] = ABSTAIN
                    else:
                        raise

        logger.info(
            "Applied %d LFs to %d data points. Label matrix shape: %s",
            m, n, L.shape,
        )

        if return_meta:
            return L, ApplierMetadata(faults=faults)
        return L

    def __repr__(self) -> str:
        return f"PandasLFApplier(n_lfs={len(self.lfs)})"
