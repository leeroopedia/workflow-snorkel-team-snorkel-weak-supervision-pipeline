"""Core labeling function abstractions.

Provides the LabelingFunction class and @labeling_function decorator
for defining heuristic labeling rules that map data points to integer
class labels or abstain (-1).

Reference: snorkel/labeling/lf/core.py
"""

from __future__ import annotations

import logging
from typing import Any, Callable, List, Mapping, Optional

logger = logging.getLogger(__name__)

# Sentinel value indicating that a labeling function abstains on a data point.
ABSTAIN: int = -1


class LabelingFunction:
    """A labeling function that maps a data point to an integer label.

    Wraps a user-defined function ``f`` that takes a data point (e.g., a
    ``pandas.Series``) and returns an integer class label (0, 1, ..., k-1)
    or ``ABSTAIN`` (-1) when the function has no opinion.

    Args:
        name: Unique name identifying this labeling function.
        f: Callable that accepts a data point and optional keyword resources,
            returning an integer label or ABSTAIN (-1).
        resources: Optional mapping of keyword arguments passed to ``f``
            alongside the data point. Useful for external dictionaries,
            lookup tables, or pre-trained models.
        pre: Optional list of preprocessor callables applied to the data
            point before ``f`` is invoked. Each preprocessor takes and
            returns a data point.

    Example::

        def keyword_lf(x):
            return 1 if "urgent" in x.text.lower() else ABSTAIN

        lf = LabelingFunction(name="keyword_urgent", f=keyword_lf)
        label = lf(data_point)  # returns 1 or -1
    """

    def __init__(
        self,
        name: str,
        f: Callable[..., int],
        resources: Optional[Mapping[str, Any]] = None,
        pre: Optional[List[Callable]] = None,
    ) -> None:
        self.name = name
        self._f = f
        self._resources = resources or {}
        self._pre = pre or []

    def __call__(self, x: Any) -> int:
        """Apply this labeling function to a data point.

        Args:
            x: A data point (e.g., pandas Series or SimpleNamespace).

        Returns:
            Integer label (0 to k-1) or ABSTAIN (-1).
        """
        x = self._preprocess(x)
        return self._f(x, **self._resources)

    def _preprocess(self, x: Any) -> Any:
        """Run all preprocessors on the data point in order."""
        for preprocessor in self._pre:
            x = preprocessor(x)
        return x

    def __repr__(self) -> str:
        return f"LabelingFunction {self.name}"


class labeling_function:
    """Decorator to create a LabelingFunction from a plain function.

    Args:
        name: Optional name override. Defaults to the function name.
        resources: Optional mapping of keyword arguments for the function.
        pre: Optional list of preprocessor callables.

    Example::

        @labeling_function()
        def keyword_urgent(x):
            return 1 if "urgent" in x.text.lower() else ABSTAIN

        # keyword_urgent is now a LabelingFunction instance
        label = keyword_urgent(data_point)
    """

    def __init__(
        self,
        name: Optional[str] = None,
        resources: Optional[Mapping[str, Any]] = None,
        pre: Optional[List[Callable]] = None,
    ) -> None:
        self.name = name
        self.resources = resources
        self.pre = pre

    def __call__(self, f: Callable[..., int]) -> LabelingFunction:
        """Wrap the decorated function as a LabelingFunction."""
        name = self.name or f.__name__
        return LabelingFunction(
            name=name,
            f=f,
            resources=self.resources,
            pre=self.pre,
        )
