from numbers import Real
from typing import Self

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _safe_import

from pgmpy.causal_discovery._baseTimeSeries import (
    BaseTimeSeriesCausalDiscovery,
)
from pgmpy.causal_discovery.ExpertKnowledge import ExpertKnowledge
from pgmpy.ci_tests._tigramite_adapter import TigramiteAdapter

tigramite = _safe_import("tigramite")


class PCMCI(BaseTimeSeriesCausalDiscovery):
    """
    PCMCI algorithm for time-series causal discovery.

    PCMCI discovers causal relationships in multivariate time-series
    data using a two-stage procedure consisting of condition selection
    and momentary conditional independence (MCI) testing.

    This implementation uses Tigramite's PCMCI algorithm and supports
    multiple time-series realizations represented using a two-level
    pandas MultiIndex.

    Parameters
    ----------
    ci_test : object, optional
        Tigramite conditional independence test. If None, ParCorr is used.

    min_lag : int, default=0
        Minimum time lag considered during causal discovery.

    max_lag : int, default=1
        Maximum time lag considered during causal discovery.

    significance_level : float, list, tuple, or None, default=0.05
        Significance level used during the PC condition selection phase.
        If a sequence or None is specified, Tigramite can optimize the
        significance level using the CI test's model selection criterion.

    testing_method : str, default="fdr_bh"
        Multiple-testing correction method. Supported values include
        "none" and "fdr_bh".

    expert_knowledge : ExpertKnowledge, optional
        Prior knowledge about required edges, forbidden edges,
        and temporal relationships between observed variables.
        If None, no expert knowledge is used.

    **kwargs
        Additional arguments forwarded to Tigramite's run_pcmci method.

    Attributes
    ----------
    causal_graph_ : numpy.ndarray
        Discovered temporal graph represented using Tigramite link marks.
        Has shape (n_variables, n_variables, max_lag + 1).

    adjacency_matrix_ : numpy.ndarray
        Binary temporal adjacency array with the same shape as
        causal_graph_. Non-empty graph entries are represented by 1.

    p_matrix_ : numpy.ndarray
        Matrix of p-values associated with the discovered relationships.

    val_matrix_ : numpy.ndarray
        Matrix of conditional independence test statistics.

    n_features_in_ : int
        Number of observed variables in the input data.

    feature_names_in_ : numpy.ndarray
        Names of the observed variables.

    ci_test_ : TigramiteAdapter
        Pgmpy-compatible representation of the conditional
        independence test.

    pcmci_ : tigramite.pcmci.PCMCI
        Initialized Tigramite PCMCI estimator.

    tigramite_data_ : tigramite.data_processing.DataFrame
        Tigramite representation of the input time-series data.

    tigramite_ci_test_ : object
        Native Tigramite conditional independence test.

    results_ : dict
        Raw results returned by Tigramite.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from pgmpy.causal_discovery import PCMCI
    >>> rng = np.random.default_rng(42)
    >>> index = pd.MultiIndex.from_product(
    ...     [["A", "B"], range(100)],
    ...     names=["series_id", "time"],
    ... )
    >>> data = pd.DataFrame(
    ...     rng.normal(size=(200, 2)),
    ...     index=index,
    ...     columns=["X", "Y"],
    ... )
    >>> estimator = PCMCI(min_lag=1, max_lag=2)
    >>> estimator.fit(data) is estimator
    True
    >>> estimator.n_features_in_
    2
    >>> estimator.causal_graph_.shape
    (2, 2, 3)

    References
    ----------
        .. [1] Runge, J., Nowack, P., Kretschmer, M., Flaxman, S.,
            and Sejdinovic, D. (2019).
            Detecting and quantifying causal associations in large
            nonlinear time series datasets.
            Science Advances, 5(11), eaau4996.
    """

    _tags = {
        "name": "pcmci",
        "data_types": ["continuous", "discrete", "mixed"],
        "identifiable_graph": "cpdag",
        "requires_target": False,
        "capability:multivariate": True,
        "capability:expert_knowledge": [],
        "assumption:causal_sufficiency": True,
        "assumption:acyclicity": True,
        "assumption:faithfulness": True,
        "assumption:linearity": False,
        "assumption:additive_noise": False,
        "assumption:gaussian_noise": False,
        "assumption:non_gaussian_noise": False,
        "assumption:low_noise": False,
    }

    def __init__(
        self,
        ci_test=None,
        min_lag=0,
        max_lag=1,
        significance_level=0.05,
        testing_method="fdr_bh",
        expert_knowledge: ExpertKnowledge | None = None,
        **kwargs,
    ):
        super().__init__(
            min_lag=min_lag,
            max_lag=max_lag,
            ci_test=ci_test,
            expert_knowledge=expert_knowledge,
        )

        self.significance_level = significance_level
        self.testing_method = testing_method
        self.kwargs = kwargs

    def _validate_parameters(self):
        """Validate PCMCI-specific parameters."""
        super()._validate_parameters()

        if self.significance_level is not None:
            values = self.significance_level

            if not isinstance(values, (list, tuple)):
                values = [values]

            if not values:
                raise ValueError("significance_level cannot be empty.")

            for alpha in values:
                if isinstance(alpha, (bool, np.bool_)):
                    raise ValueError("significance_level cannot be a boolean.")

                if not isinstance(alpha, Real):
                    raise TypeError("significance_level must contain real numbers.")

                if not 0 < float(alpha) < 1:
                    raise ValueError("significance_level must be between 0 and 1.")

        if self.testing_method not in ("none", "fdr_bh"):
            raise ValueError("testing_method must be 'none' or 'fdr_bh'.")

    def _initialize_algorithm(self):
        """Initialize the Tigramite PCMCI estimator."""
        from tigramite import data_processing as dp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI as TigramitePCMCI

        self.tigramite_ci_test_ = ParCorr() if self.ci_test is None else self.ci_test

        data = {i: series.to_numpy(dtype=float) for i, series in enumerate(self.series_data_.values())}

        self.tigramite_data_ = dp.DataFrame(
            data=data,
            var_names=self.variable_names_,
            analysis_mode="multiple",
        )

        self.pcmci_ = TigramitePCMCI(
            dataframe=self.tigramite_data_,
            cond_ind_test=self.tigramite_ci_test_,
        )

        # Use the CI test configured by the Tigramite estimator.
        self.tigramite_ci_test_ = self.pcmci_.cond_ind_test

        self.ci_test_ = TigramiteAdapter(
            ci_test=self.tigramite_ci_test_,
            variable_names=self.variable_names_,
            max_lag=self.max_lag,
        )

    def _fit(self, X: pd.DataFrame, **fit_params) -> Self:
        """
        Learn the temporal causal graph from the input data.

        Parameters
        ----------
        X : pandas.DataFrame
            Validated time-series data.

        **fit_params
            Additional arguments forwarded to Tigramite's run_pcmci.

        Returns
        -------
        self : PCMCI
            The fitted estimator.
        """
        self._initialize_algorithm()

        run_kwargs = {
            **self.kwargs,
            **fit_params,
            "tau_min": self.min_lag,
            "tau_max": self.max_lag,
            "pc_alpha": self.significance_level,
            "fdr_method": self.testing_method,
            "link_assumptions": self.expert_knowledge,
        }

        self.results_ = self.pcmci_.run_pcmci(**run_kwargs)
        self._process_discovery_results(self.results_)

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = X.columns.to_numpy()

        return self

    def _process_discovery_results(self, results):
        """Validate and store the results returned by Tigramite."""
        if not isinstance(results, dict):
            raise TypeError("PCMCI results must be returned as a dictionary.")

        expected_shape = (
            self.n_variables_,
            self.n_variables_,
            self.max_lag + 1,
        )

        matrices = {}

        for key in ("graph", "p_matrix", "val_matrix"):
            if key not in results:
                raise ValueError(f"PCMCI results are missing required key: {key}.")

            matrix = np.asarray(results[key])

            if matrix.shape != expected_shape:
                raise ValueError(f"Invalid shape for {key}. Expected {expected_shape}, got {matrix.shape}.")

            matrices[key] = matrix

        self.causal_graph_ = matrices["graph"]
        self.p_matrix_ = matrices["p_matrix"]
        self.val_matrix_ = matrices["val_matrix"]

        self.adjacency_matrix_ = (self.causal_graph_ != "").astype(int)
