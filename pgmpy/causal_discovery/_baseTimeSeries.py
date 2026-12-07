import warnings
from abc import ABC, abstractmethod
from numbers import Integral
from typing import Self

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from skbase.base import BaseObject
from sklearn.base import BaseEstimator
from sklearn.utils.validation import validate_data

from pgmpy.causal_discovery.ExpertKnowledge import ExpertKnowledge

TIGRAMITE_LINK_MARKS = {
    "-->",
    "<--",
    "<->",
    "-?>",
    "o-o",
    "o?o",
    "<?>",
}

LINK_MARK_ALIASES = {
    "->": "-->",
    "<-": "<--",
    "<>": "<->",
}


class BaseTimeSeriesCausalDiscovery(BaseEstimator, BaseObject, ABC):
    """
    Base class for time-series causal discovery estimators.

    Provides common functionality for validating time-series data,
    preparing multiple realizations, handling temporal expert knowledge,
    and fitting causal discovery algorithms.

    Input data must be a pandas DataFrame with a two-level MultiIndex.
    The first level identifies the time series and the second level
    identifies the time point. Each column represents an observed
    variable.

    Parameters
    ----------
    min_lag : int, default=0
        Minimum time lag considered during causal discovery.

    max_lag : int, default=1
        Maximum time lag considered during causal discovery.

    ci_test : object, optional
        Conditional independence test used by the discovery algorithm.

    expert_knowledge : ExpertKnowledge, optional
        Prior knowledge about required edges, forbidden edges,
        and temporal relationships between observed variables.
        If None, no expert knowledge is used.

    Attributes
    ----------
    n_features_in_ : int
        Number of observed variables.

    feature_names_in_ : numpy.ndarray
        Names of the observed variables.

    series_ids_ : pandas.Index
        Unique time-series identifiers.

    n_series_ : int
        Number of time-series realizations.

    n_observations_ : int
        Total number of observations across all realizations.

    series_data_ : dict
        Mapping from series identifiers to individual DataFrames.

    series_lengths_ : dict
        Number of observations in each time series.

    variable_names_ : list
        Names of the observed variables.

    n_variables_ : int
        Number of observed variables.

    X_ : pandas.DataFrame
        Validated time-series data sorted within each realization.

    expertknowledge_ : dict or None
        Validated and normalized temporal expert knowledge.

    Notes
    -----
    Concrete causal discovery estimators must implement the _fit method.
    """

    _tags = {
        "object_type": "causal_discovery",
        "name": None,
        "data_types": ["continuous", "discrete", "mixed"],
        "identifiable_graph": None,
        "requires_target": False,
        "capability:multivariate": None,
        "capability:expert_knowledge": None,
        "assumption:causal_sufficiency": None,
        "assumption:acyclicity": None,
        "assumption:faithfulness": None,
        "assumption:linearity": None,
        "assumption:additive_noise": None,
        "assumption:gaussian_noise": None,
        "assumption:non_gaussian_noise": None,
        "assumption:low_noise": None,
    }

    __eq__ = BaseEstimator.__eq__
    __hash__ = BaseEstimator.__hash__

    def __init__(
        self,
        min_lag=0,
        max_lag=1,
        ci_test=None,
        expert_knowledge: ExpertKnowledge | None = None,
    ):
        super().__init__()

        self.min_lag = min_lag
        self.max_lag = max_lag
        self.ci_test = ci_test
        self.expert_knowledge = expert_knowledge

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()

        tags.input_tags.categorical = False
        tags.input_tags.allow_nan = False
        tags.input_tags.positive_only = False
        tags.target_tags.required = False

        return tags

    def _validate_parameters(self):
        """Validate the time-lag parameters."""
        for name in ("min_lag", "max_lag"):
            value = getattr(self, name)

            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer.")

        if self.min_lag > self.max_lag:
            raise ValueError("min_lag cannot be greater than max_lag.")

    def _check_fit_data(self, X):
        """
        Validate the input time-series data.

        Parameters
        ----------
        X : pandas.DataFrame
            Time-series data with a two-level MultiIndex.

        Returns
        -------
        X : pandas.DataFrame
            Validated input data.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if not isinstance(X.index, pd.MultiIndex) or X.index.nlevels != 2:
            raise ValueError("Input data must have a two-level MultiIndex.")

        if X.index.to_frame(index=False).isna().to_numpy().any():
            raise ValueError("The index must not contain missing values.")

        if X.index.has_duplicates:
            raise ValueError("Time series contain duplicate time points.")

        if X.columns.has_duplicates:
            raise ValueError("Variable names must be unique.")

        if not all(isinstance(name, str) for name in X.columns):
            raise TypeError("Variable names must be strings.")

        for column in X.columns:
            if not is_numeric_dtype(X[column].dtype):
                raise TypeError(f"Column '{column}' must contain numeric values.")

        validate_data(
            self,
            X=X,
            dtype="numeric",
            accept_sparse=False,
            ensure_all_finite=True,
            ensure_min_samples=2,
            ensure_min_features=1,
            reset=True,
        )

        for column in X.columns:
            if X[column].nunique() == 1:
                raise ValueError(f"Variable '{column}' is constant (zero variance).")

        return X

    def _prepare_data(self, X):
        """Separate time-series realizations and store their metadata."""
        self.series_ids_ = X.index.get_level_values(0).unique()
        self.series_data_ = {}

        for series_id in self.series_ids_:
            series = X.xs(series_id, level=0)

            if len(series) <= self.max_lag:
                raise ValueError(f"Series {series_id!r} must contain more observations than max_lag.")

            if not series.index.is_monotonic_increasing:
                warnings.warn(
                    f"Series {series_id!r} is not sorted by time. It will be sorted before discovery.",
                    UserWarning,
                    stacklevel=2,
                )

                series = series.sort_index()

            self.series_data_[series_id] = series

        self.series_lengths_ = {series_id: len(series) for series_id, series in self.series_data_.items()}

        self.X_ = pd.concat(
            self.series_data_,
            names=X.index.names,
        )

        self.n_series_ = len(self.series_ids_)
        self.n_observations_ = len(self.X_)
        self.n_variables_ = X.shape[1]
        self.variable_names_ = list(X.columns)

    def _convert_link_mark(self, mark):
        """Normalize a temporal link mark."""
        if not isinstance(mark, str):
            raise TypeError("Link marks must be strings.")

        mark = LINK_MARK_ALIASES.get(mark, mark)

        if mark not in TIGRAMITE_LINK_MARKS:
            raise ValueError(f"Unsupported link mark: {mark!r}.")

        return mark

    def _validate_expert_knowledge(self):
        """
        Validate temporal expert knowledge.

        Expert knowledge is represented as a dictionary mapping child
        variable indices to parent variables, lags, and link marks.

        For example, {1: {(0, -1): "-->"}} specifies a relationship
        from variable 0 at lag -1 to variable 1 at the current time.
        """
        if self.expert_knowledge is None:
            self.expertknowledge_ = None
            return

        if not isinstance(self.expert_knowledge, dict):
            raise TypeError("expertknowledge must be a dictionary.")

        assumptions = {}

        for child, parents in self.expert_knowledge.items():
            if isinstance(child, (bool, np.bool_)) or not isinstance(child, Integral):
                raise TypeError("Child indices must be integers.")

            child = int(child)

            if not 0 <= child < self.n_variables_:
                raise ValueError(f"Invalid child index: {child}.")

            if not isinstance(parents, dict):
                raise TypeError(f"Expert knowledge for child {child} must be a dictionary.")

            assumptions[child] = {}

            for parent, mark in parents.items():
                if not isinstance(parent, tuple) or len(parent) != 2:
                    raise ValueError("Each parent must be represented as (variable, lag).")

                variable, lag = parent

                if isinstance(variable, (bool, np.bool_)) or not isinstance(variable, Integral):
                    raise TypeError("Parent variable indices must be integers.")

                if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, Integral):
                    raise TypeError("Parent lags must be integers.")

                variable = int(variable)
                lag = int(lag)

                if not 0 <= variable < self.n_variables_:
                    raise ValueError(f"Invalid parent variable index: {variable}.")

                if not -self.max_lag <= lag <= -self.min_lag:
                    raise ValueError(f"Invalid lag {lag}. Expected a lag between {-self.max_lag} and {-self.min_lag}.")

                assumptions[child][(variable, lag)] = self._convert_link_mark(mark)

        self.expertknowledge_ = assumptions

    def fit(self, X: pd.DataFrame, y=None, **fit_params) -> Self:
        """
        Fit a causal discovery algorithm to time-series data.

        Parameters
        ----------
        X : pandas.DataFrame
            Time-series observations with a two-level MultiIndex.

        y : None, optional
            Ignored. Included for compatibility with sklearn estimators.

        **fit_params
            Additional parameters passed to the underlying algorithm.

        Returns
        -------
        self : BaseTimeSeriesCausalDiscovery
            The fitted causal discovery estimator.
        """
        self._validate_parameters()

        X = self._check_fit_data(X)
        self._prepare_data(X)
        self._validate_expert_knowledge()

        result = self._fit(self.X_, **fit_params)

        # Narrow estimator tags based on the CI test used for fitting.
        ci_test = getattr(self, "ci_test_", None)

        if isinstance(ci_test, BaseObject):
            base_tags = type(self).get_class_tags()
            ci_tags = ci_test.get_tags()

            data_types = base_tags["data_types"]
            ci_data_types = ci_tags.get("data_types", data_types)

            assumptions = {
                key: bool(value) or bool(ci_tags.get(key))
                for key, value in base_tags.items()
                if key.startswith("assumption:")
            }

            self.set_tags(
                data_types=[dtype for dtype in data_types if dtype in ci_data_types],
                **assumptions,
            )

        return result

    @abstractmethod
    def _fit(self, X: pd.DataFrame, **fit_params) -> Self:
        """Learn the temporal causal graph from the validated data."""
        raise NotImplementedError
