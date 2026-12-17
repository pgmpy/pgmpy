from collections import deque
from collections.abc import Callable, Generator, Hashable
from itertools import combinations, permutations

import narwhals.stable.v2 as nw
import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skbase.base import BaseObject
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LassoLarsIC, LinearRegression
from sklearn.metrics import (
    adjusted_mutual_info_score,
    mutual_info_score,
    normalized_mutual_info_score,
)
from sklearn.utils.validation import check_is_fitted, validate_data
from tqdm.auto import tqdm

from pgmpy import config, logger
from pgmpy.base import DAG, UndirectedGraph
from pgmpy.ci_tests import BaseCITest, IndependenceMatch, get_ci_test
from pgmpy.independencies import Independencies
from pgmpy.metrics import get_metric
from pgmpy.structure_score import BaseStructureScore
from pgmpy.utils import _validate_dataframe, get_dataset_type, preprocess_data


class BaseCausalDiscovery(BaseEstimator, BaseObject):
    """
    Base class for all causal discovery estimators in pgmpy.

    Sets the sklearn tags and defines methods common to all causal discovery methods, such as checks for input data.
    Every causal discovery method in pgmpy inherits this class.
    """

    _tags = {
        "object_type": "causal_discovery",
        "name": None,
        "data_types": ["discrete", "continuous", "mixed"],
        "identifiable_graph": None,
        "requires_target": None,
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

    # Use sklearn's identity-based semantics instead for eq and hash.
    __eq__ = BaseEstimator.__eq__
    __hash__ = BaseEstimator.__hash__

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = False
        tags.input_tags.positive_only = False
        tags.target_tags.required = False
        return tags

    @staticmethod
    def _to_pandas(nw_df: nw.DataFrame) -> pd.DataFrame:
        """Convert a Narwhals DataFrame to a pandas DataFrame."""
        native = nw.to_native(nw_df)
        if isinstance(native, pd.DataFrame):
            return native
        try:
            return nw_df.to_pandas()
        except (ImportError, ModuleNotFoundError):
            return pd.DataFrame({c: nw_df.get_column(c).to_numpy() for c in nw_df.columns})

    def _check_fit_data(self, X):
        """Check the input data for fitting the causal discovery algorithm.

        Parameters
        ----------
        X: pd.DataFrame, pl.DataFrame, pa.Table, cudf.DataFrame, modin.pandas.DataFrame, np.ndarray, or nw.DataFrame
            The data to fit the causal discovery algorithm on.
        """
        X, nw_df = _validate_dataframe(X)
        n_samples, n_features = nw_df.shape

        df_pandas = X if isinstance(X, pd.DataFrame) else None
        supported_types = type(self).get_class_tag("data_types")
        if supported_types is not None:
            if df_pandas is None:
                df_pandas = BaseCausalDiscovery._to_pandas(nw_df)
            df_pandas, _ = preprocess_data(df_pandas, data_types=supported_types)
            dataset_type = get_dataset_type(df_pandas)
            if isinstance(X, pd.DataFrame):
                X = df_pandas
                nw_df = nw.from_native(X, eager_only=True)

            if dataset_type not in supported_types:
                raise ValueError(
                    f"{type(self).__name__} supports {supported_types} data, but the data is {dataset_type}."
                )

        for col in nw_df.columns:
            if nw_df.get_column(col).n_unique() == 1:
                raise ValueError(
                    f"Variable '{col}' is constant (zero variance). Remove it before fitting {type(self).__name__}."
                )

        if all(isinstance(c, str) for c in nw_df.columns):
            self.feature_names_in_ = np.asarray(nw_df.columns, dtype=object)
        else:
            default_names = [f"x{i}" for i in range(n_features)]
            self.feature_names_in_ = np.asarray(default_names, dtype=object)
            nw_df = nw_df.rename(dict(zip(nw_df.columns, default_names)))
            if df_pandas is not None:
                df_pandas = df_pandas.set_axis(default_names, axis=1)
            if isinstance(X, pd.DataFrame):
                X = df_pandas

        self.n_features_in_ = n_features

        if not getattr(self, "_supports_narwhals", False):
            return df_pandas if df_pandas is not None else BaseCausalDiscovery._to_pandas(nw_df)
        if isinstance(X, pd.DataFrame):
            return X
        return nw_df

    def fit(self, X, y=None, **fit_params):
        """Fit data (`X`) to a causal graph. The method calls the `_fit` method, which must be implemented separately in
        any causal discovery algorithm inheriting from `BaseCausalDiscovery`. Additional keyword arguments are passed to
        `_fit`.

        After fitting, a wrapped estimator (`estimator_`) sets every tag except `name`, and a CI test, score or pairwise
        estimator narrows `data_types` and the `assumption:*` tags.
        """
        # Step 1: Run checks on the dataset.
        X = self._check_fit_data(X)

        # Step 2: Run the fitting algorithm.
        result = self._fit(X, **fit_params)

        # Step 3: Take over the tags of a wrapped causal discovery estimator.
        estimator = getattr(self, "estimator_", None)
        if estimator is not None:
            tags = type(self).get_class_tags()
            tags.update(
                {key: value for key, value in estimator.get_tags().items() if key != "name" and value is not None}
            )
            self.set_tags(**tags)

        # Step 4: Narrow the data types and the assumptions to the components used for fitting.
        components = [getattr(self, name, None) for name in ("ci_test_", "scoring_method_", "pairwise_estimator_")]
        components = [component for component in components if component is not None]
        if components:
            base_tags = self.get_tags() if estimator is not None else type(self).get_class_tags()
            data_types = base_tags["data_types"]
            assumptions = {key: bool(value) for key, value in base_tags.items() if key.startswith("assumption:")}
            for component in components:
                component_tags = component.get_tags() if isinstance(component, BaseObject) else {}
                component_types = component_tags.get("data_types", data_types)
                data_types = [t for t in data_types if t in component_types]
                assumptions = {key: value or bool(component_tags.get(key)) for key, value in assumptions.items()}
            self.set_tags(data_types=data_types, **assumptions)
        return result

    def score(
        self,
        X=None,
        true_graph=None,
        metric=None,
    ):
        """
        Method to calculate the score of the fitted causal graph.

        The score can be calculated either against a dataset (`X`) or against a ground truth model (`true_graph`).
        Hence, only one of the two parameters should be provided. Depending on whether `X` is provided or
        `true_graph`, the `metric` should be chosen accordingly.

        Parameters
        ----------
        X : pd.DataFrame, pl.DataFrame, pa.Table, cudf.DataFrame, modin.pandas.DataFrame,
            np.ndarray, or nw.DataFrame, optional
            Test data used for scoring the learned causal model. If provided, `metric` must be a metric that
            compares against data, i.e. one with ``requires_true_graph=False``.

        true_graph : pgmpy.base.DAG, optional
            The true model graph for scoring the learned causal model. If provided, `metric` must be a metric
            that compares graphs, i.e. one with ``requires_true_graph=True``.

        metric : str or pgmpy.metrics._Base.*Metric instance, optional
            Method to be used for calculating the score, resolved via :func:`pgmpy.metrics.get_metric`. If
            ``None``, a default metric appropriate for the provided argument (`X` or `true_graph`) is used.

        Returns
        -------
        score : float or other type
            The calculated score of the learned causal graph according to the specified scoring method. The exact
            return type depends on the chosen metric and may be a float, pandas.DataFrame, tuple, or another
            metric-specific type.

        Examples
        --------
        >>> from pgmpy.causal_discovery import PC
        >>> from pgmpy.datasets import load_dataset
        >>> dataset = load_dataset("lead")
        >>> data = dataset.data
        >>> dag = PC(return_type="dag").fit(data)
        >>> score = dag.score(X=data, metric="correlation_score")
        """
        check_is_fitted(self, "causal_graph_")

        # Case 1: When data is provided.
        if X is not None:
            if not isinstance(X, (np.ndarray, pd.DataFrame)):
                nw_df = X if isinstance(X, nw.DataFrame) else nw.from_native(X, eager_only=True)
                X = BaseCausalDiscovery._to_pandas(nw_df)

            validate_data(
                self,
                X=X,
                dtype=None,
                accept_sparse=False,
                ensure_all_finite=True,
                reset=False,
            )

            if isinstance(X, np.ndarray) or not all(isinstance(c, str) for c in X.columns):
                cols = (
                    list(self.feature_names_in_)
                    if hasattr(self, "feature_names_in_")
                    else list(self.causal_graph_.nodes())
                )
                X = pd.DataFrame(X, columns=cols) if isinstance(X, np.ndarray) else X.set_axis(cols, axis=1)

            return get_metric(metric, requires_true_graph=False).evaluate(X, self.causal_graph_)

        # Case 2: When true graph is provided.
        elif true_graph is not None:
            return get_metric(metric, requires_true_graph=True).evaluate(
                true_causal_graph=true_graph, est_causal_graph=self.causal_graph_
            )
        else:
            raise ValueError("Either `X` or `true_graph` needs to be specified")


class BaseOrderDiscovery(BaseCausalDiscovery):
    """
    Base class for causal discovery by estimating causal ordering.

    This class provides shared functionality for causal ordering based discovery method. The standard pattern is: 1. Use
    a method to estimate the causal ordering, 2. Use the causal ordering to estimate the DAG. This pattern is followed
    by many causal discovery methods such as LinGAM class of methods, Var/R2-Sortability methods. This base class
    provides the shared functionality for the second step. The first step is left to the subclasses to implement.
    Currently only one approach is implemented, regress each variable on its predecessors and selects parents using
    adaptive Lasso with a BIC-selected penalty :cite:p:`Reisach2021`.

    Parameters
    ----------
    estimator : sklearn-style regression estimator, default=None
        Regressor supplying the adaptive weights through its ``coef_`` attribute. If None, uses
        :class:`sklearn.linear_model.LinearRegression`. The estimator is cloned before fitting. Subclasses may also use
        it to estimate the causal order.

    return_type : str, default="dag"
        The graph type stored in ``causal_graph_``: ``"dag"`` or ``"pdag"``. The ``"pdag"`` option returns the completed
        PDAG representing the learned DAG's Markov equivalence class, so some edges can become undirected.
    """

    def __init__(self, estimator: BaseEstimator | None = None, return_type: str = "dag") -> None:
        """Configure the initial regressor and the learned graph representation."""
        super().__init__()
        self.estimator = estimator
        self.return_type = return_type

    def _estimate_dag_from_causal_order(
        self, X: pd.DataFrame, causal_order: list[Hashable], *, regressor: BaseEstimator | None = None
    ) -> DAG:
        """Return a DAG by regressing each variable on its predecessors.

        Parameters
        ----------
        X : pandas.DataFrame
            Validated, original data used to learn the graph. Algorithms that
            transform data while estimating a causal order should pass the original data here.

        causal_order : list of hashable
            Estimated causal order, containing each input column exactly once.
            Parents are selected only from earlier variables, making this a valid
            causal order of the learned DAG.

        regressor : sklearn-style regression estimator, default=None
            Working regressor already cloned by the ordering step. If supplied,
            it is reused and fitted in place, preserving its state between steps.
            Otherwise, clone ``self.estimator`` or use a default linear regressor.

        Returns
        -------
        dag : pgmpy.base.DAG
            Estimated graph, including variables with no selected edges. The caller
            handles graph conversion and assignment of fitted attributes.
        """
        model_reg = regressor
        if model_reg is None:
            model_reg = clone(self.estimator) if self.estimator is not None else LinearRegression()
        model = DAG()
        model.add_nodes_from(causal_order)

        for i in range(1, len(causal_order)):
            target = causal_order[i]
            potential_parents = causal_order[:i]
            y = X[target].to_numpy().ravel()
            predictors = X[potential_parents].to_numpy()

            model_reg.fit(predictors, y)
            weights = np.abs(model_reg.coef_)

            sparse_reg = LassoLarsIC(criterion="bic")
            sparse_reg.fit(predictors * weights, y)
            coefs = sparse_reg.coef_ * weights

            for idx, coef in enumerate(coefs):
                if coef != 0:
                    model.add_edge(potential_parents[idx], target)

        return model


class _ConstraintMixin:
    """
    Base class for all constraint-based causal discovery estimators.
    """

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
        independencies: Independencies = None,
    ):
        """Fit data (`X`) and independence relations (optional) to a causal graph. The method
        calls the `_fit` method, which must be implemented separately in any causal
        discovery algorithm inheriting from `BaseConstraintCausalDiscovery`.
        """
        return super().fit(X, y, independencies=independencies)

    def _build_skeleton(
        self,
        data,
        independencies=None,
        variant: str = "stable",
        ci_test: str | Callable | None = None,
        significance_level: float = 0.01,
        max_cond_vars: int = 5,
        expert_knowledge=None,
        n_jobs: int = -1,
        show_progress: bool = True,
        **kwargs,
    ) -> tuple[UndirectedGraph, dict[tuple[str, str], set[str]]]:
        """
        Estimates a graph skeleton (UndirectedGraph) from a set of independencies
        using (the first part of) the PC algorithm.

        The independencies can either be provided as an instance of the
        `Independencies`-class or by passing a decision function that decides any
        conditional independency assertion. Returns a tuple `(skeleton, separating_sets)`.

        If an Independencies-instance is passed, the contained IndependenceAssertions
        have to admit a faithful BN representation. This is the case if
        they are obtained as a set of d-separations of some Bayesian network or
        if the independence assertions are closed under the semi-graphoid axioms.
        Otherwise, the procedure may fail to identify the correct structure.

        Parameters
        ----------
        variant: str (one of "orig", "stable", "parallel")
            The variant of PC algorithm to run.
                "orig": The original PC algorithm. Might not give the same
                        results in different runs but does less independence
                        tests compared to stable.
                "stable": Gives the same result in every run but does needs to
                        do more statistical independence tests.
                "parallel": Parallel version of PC Stable. Can run on multiple
                        cores with the same result on each run.

        ci_test: str or fun
            The statistical test to use for testing conditional independence in
            the dataset. If `str` values should be one of:
                "independence_match": If using this option, an additional parameter
                        `independencies` must be specified.
                "chi_square": Uses the Chi-Square independence test. This works
                        only for discrete datasets.
                "pearsonr": Uses the partial correlation based on pearson
                        correlation coefficient to test independence. This works
                        only for continuous datasets.
                "g_sq": G-test. Works only for discrete datasets.
                "log_likelihood": Log-likelihood test. Works only for discrete dataset.
                "freeman_tuckey": Freeman Tuckey test. Works only for discrete dataset.
                "modified_log_likelihood": Modified Log Likelihood test. Works only for discrete variables.
                "neyman": Neyman test. Works only for discrete variables.
                "cressie_read": Cressie Read test. Works only for discrete variables.

        significance_level: float (default: 0.01)
            The statistical tests use this value to compare with the p-value of
            the test to decide whether the tested variables are independent or
            not. Different tests can treat this parameter differently:
                1. Chi-Square: If p-value > significance_level, it assumes that the
                    independence condition satisfied in the data.
                2. pearsonr: If p-value > significance_level, it assumes that the
                    independence condition satisfied in the data.

        max_cond_vars: int (default: 5)
            The maximum number of variables to condition on while testing
            independence.

        expert_knowledge: pgmpy.causal_discovery.ExpertKnowledge instance
            Expert knowledge to be used with the algorithm.

        n_jobs: int (default: -1)
            The number of jobs to run in parallel.

        show_progress: bool (default: True)
            If True, shows a progress bar while running the algorithm.


        Returns
        -------
        skeleton: UndirectedGraph
            An estimate for the undirected graph skeleton of the BN underlying the data.

        separating_sets: dict
            A dict containing for each pair of not directly connected nodes a
            separating set ("witnessing set") of variables that makes them
            conditionally independent. (needed for edge orientation procedures)

        References
        ----------
        - :footcite:t:`neapolitan_2009` (Section 10.1.2, Algorithm 10.2, page 550).
        - :footcite:t:`koller_friedman_2009` (Section 3.4.2.1, page 85, Algorithm 3.3).
        """
        # Initialize initial values and structures.
        lim_neighbors = 0
        separating_sets = dict()
        if independencies is not None:
            ci_test = IndependenceMatch(independencies=independencies)
        else:
            ci_test = get_ci_test(test=ci_test, data=data)

        if show_progress and config.SHOW_PROGRESS:
            pbar = tqdm(total=max_cond_vars)
            pbar.set_description("Working for n conditional variables: 0")

        if variant == "parallel":
            parallel_pool = Parallel(n_jobs=n_jobs, prefer="threads")

        variables = list(data.columns.values)

        # Step 1: Initialize a fully connected undirected graph
        graph = nx.complete_graph(n=variables, create_using=nx.Graph)
        if expert_knowledge is None:
            temporal_ordering, required_edges, forbidden_edges = {}, set(), set()
        else:
            temporal_ordering = expert_knowledge.temporal_ordering_
            required_edges = expert_knowledge.required_edges_
            forbidden_edges = expert_knowledge.forbidden_edges_

        required_pairs = {frozenset(edge) for edge in required_edges}

        # Remove edges that are forbidden in both directions. Directed forbidden are enforced as orientations after the
        # skeleton is learned.
        graph.remove_edges_from([(u, v) for (u, v) in forbidden_edges if (v, u) in forbidden_edges])

        # Exit condition: 1. If all the nodes in graph has less than `lim_neighbors` neighbors.
        #             or  2. `lim_neighbors` is greater than `max_conditional_variables`.
        while not all([len(list(graph.neighbors(var))) < lim_neighbors for var in variables]):
            # Step 2: Iterate over the edges and find a conditioning set of
            # size `lim_neighbors` which makes u and v independent.
            if variant == "orig":
                for u, v in graph.edges():
                    if frozenset((u, v)) not in required_pairs:
                        for separating_set in self._get_potential_sepsets(
                            u, v, temporal_ordering, graph, lim_neighbors
                        ):
                            # If a conditioning set exists remove the edge, store the separating set
                            # and move on to finding conditioning set for next edge.
                            if ci_test(
                                u,
                                v,
                                separating_set,
                                significance_level=significance_level,
                            ):
                                separating_sets[frozenset((u, v))] = separating_set
                                graph.remove_edge(u, v)
                                break

            elif variant == "stable":
                neighbors = {node: set(graph.neighbors(node)) for node in variables}
                edges_to_remove = []
                # In case of stable, precompute neighbors as this is the stable algorithm.
                for u, v in graph.edges():
                    if frozenset((u, v)) not in required_pairs:
                        sep_vars = set()
                        found_independence = False
                        for separating_set in self._get_potential_sepsets(
                            u,
                            v,
                            temporal_ordering,
                            graph,
                            lim_neighbors,
                            neighbors=neighbors,
                        ):
                            if ci_test(
                                u,
                                v,
                                separating_set,
                                significance_level=significance_level,
                            ):
                                found_independence = True
                                sep_vars.update(separating_set)
                        if found_independence:
                            separating_sets[frozenset((u, v))] = tuple(sorted(sep_vars, key=repr))
                            edges_to_remove.append((u, v))
                graph.remove_edges_from(edges_to_remove)

            elif variant == "parallel":

                def _parallel_fun(u, v):
                    sep_vars = set()
                    found_independence = False
                    for separating_set in self._get_potential_sepsets(u, v, temporal_ordering, graph, lim_neighbors):
                        if ci_test(
                            u,
                            v,
                            separating_set,
                            significance_level=significance_level,
                        ):
                            found_independence = True
                            sep_vars.update(separating_set)
                    if found_independence:
                        return (u, v), tuple(sorted(sep_vars, key=repr))

                results = parallel_pool(
                    delayed(_parallel_fun)(u, v) for (u, v) in graph.edges() if frozenset((u, v)) not in required_pairs
                )
                for result in results:
                    if result is not None:
                        (u, v), sep_set = result
                        graph.remove_edge(u, v)
                        separating_sets[frozenset((u, v))] = sep_set

            else:
                raise ValueError(f"variant must be one of (orig, stable, parallel). Got: {variant}")

            # Step 3: After iterating over all the edges, expand the search space by increasing the size
            #         of conditioning set by 1.
            if lim_neighbors >= max_cond_vars:
                logger.info(f"Reached the maximum number of conditional variables ({max_cond_vars}). Exiting.")
                break
            lim_neighbors += 1

            if show_progress and config.SHOW_PROGRESS:
                pbar.update(1)
                pbar.set_description(f"Working for n conditional variables: {lim_neighbors}")

        if show_progress and config.SHOW_PROGRESS:
            pbar.update(max_cond_vars - lim_neighbors)
            pbar.close()

        return graph, separating_sets

    def _get_colliders(self) -> list[tuple[Hashable, Hashable, Hashable]]:
        """
        Returns the unshielded colliders ``(X, Y, Z)`` of ``skeleton_``: ``X - Z - Y`` with ``X``, ``Y`` not adjacent.

        With ``orient_rule=None``, ``Z`` is a collider if it is not in the separating set of ``X`` and ``Y``. With
        ``"pvalue"`` or ``"effect"``, ``X`` and ``Y`` are tested given every subset of their neighbors, and the
        colliders are sorted from the strongest. Pairs without a separating set, i.e. removed by expert knowledge, are
        skipped.
        """
        # Step 0: Validate the orientation rule and CI test.
        if self.orient_rule not in (None, "pvalue", "effect"):
            raise ValueError(f"orient_rule must be one of None, 'pvalue', or 'effect'. Got {self.orient_rule!r}.")

        # Step 1: Without an orient_rule, a common neighbor outside the separating set is a collider.
        colliders = []
        if self.orient_rule is None:
            for X, Y in combinations(sorted(self.skeleton_.nodes()), 2):
                if self.skeleton_.has_edge(X, Y) or frozenset((X, Y)) not in self.separating_sets_:
                    continue
                for Z in sorted(set(self.skeleton_.neighbors(X)) & set(self.skeleton_.neighbors(Y))):
                    if Z not in self.separating_sets_[frozenset((X, Y))]:
                        colliders.append((X, Y, Z))
            return colliders

        if not isinstance(self.ci_test_, BaseCITest):
            raise ValueError(
                f"orient_rule={self.orient_rule!r} requires a BaseCITest instance, got {type(self.ci_test_).__name__}."
            )

        # Step 2: Otherwise, test X and Y given every subset of their neighbors. A common neighbor Z is a collider if
        #         the subsets without Z give a higher p-value (or a lower effect size) than the subsets with Z.
        candidates = []
        for X, Y in combinations(sorted(self.skeleton_.nodes()), 2):
            if self.skeleton_.has_edge(X, Y) or frozenset((X, Y)) not in self.separating_sets_:
                continue
            common_neighbors = set(self.skeleton_.neighbors(X)) & set(self.skeleton_.neighbors(Y))
            if not common_neighbors:
                continue

            potential = sorted(
                (set(self.skeleton_.neighbors(X)) - {Y}) | (set(self.skeleton_.neighbors(Y)) - {X}),
                key=repr,
            )
            results = []
            for size in range(min(len(potential), self.max_cond_vars) + 1):
                for subset in combinations(potential, size):
                    self.ci_test_(X=X, Y=Y, Z=list(subset), significance_level=self.significance_level)
                    results.append((subset, self.ci_test_.p_value_, self.ci_test_.effect_size_))

            for Z in common_neighbors:
                if self.orient_rule == "pvalue":
                    max_p_with = max((p for s, p, _ in results if Z in s), default=-1.0)
                    max_p_without = max((p for s, p, _ in results if Z not in s), default=-1.0)
                    is_collider = max_p_without > max_p_with
                    priority = max_p_with
                else:
                    min_eff_with = min((e for s, _, e in results if Z in s), default=float("inf"))
                    min_eff_without = min((e for s, _, e in results if Z not in s), default=float("inf"))
                    is_collider = min_eff_without < min_eff_with
                    priority = -min_eff_with

                if is_collider:
                    candidates.append((priority, X, Y, Z))

        # Step 3: Sort the colliders from the strongest.
        candidates.sort(key=lambda c: c[0])
        for _, X, Y, Z in candidates:
            colliders.append((X, Y, Z))
        return colliders

    @staticmethod
    def _get_potential_sepsets(
        u: Hashable,
        v: Hashable,
        temporal_ordering: dict[Hashable, int],
        graph: UndirectedGraph,
        lim_neighbors: int,
        neighbors: dict[Hashable, set[Hashable]] = None,
    ) -> set[tuple]:
        """
        Return the temporally consistent candidate separating sets of `u`, `v`.

        Each candidate is a sorted tuple of size ``lim_neighbors`` drawn from
        the neighbors of ``u`` or ``v``. With a temporal ordering, the neighbors
        of each endpoint that lie in a later tier than that endpoint are
        excluded. Sorting both input sets makes ``combinations`` yield
        lex-sorted tuples, so the union of the two halves deduplicates directly
        via set semantics.

        Parameters
        ----------
        u: variable
            The node whose neighbors are being considered for separating set.

        v: variable
            The node along with u whose separating set is being calculated.

        temporal_ordering: dict
            The temporal ordering of variables according to prior knowledge.

        graph: UndirectedGraph
            The graph where separating sets are being calculated for the edges.

        lim_neighbors: int
            The maximum number of neighbours (conditioning variables) for u, v.

        Returns
        -------
        sepsets: set[tuple]
            Unique candidate separating sets of size ``lim_neighbors``.
        """

        if neighbors is not None:
            separating_set_u = neighbors[u].copy()
            separating_set_v = neighbors[v].copy()
        else:
            separating_set_u = set(graph.neighbors(u)).copy()
            separating_set_v = set(graph.neighbors(v)).copy()
        separating_set_u.discard(v)
        separating_set_v.discard(u)

        if temporal_ordering != dict():
            separating_set_u = {neigh for neigh in separating_set_u if temporal_ordering[neigh] <= temporal_ordering[u]}
            separating_set_v = {neigh for neigh in separating_set_v if temporal_ordering[neigh] <= temporal_ordering[v]}

        sorted_u = sorted(separating_set_u, key=repr)
        sorted_v = sorted(separating_set_v, key=repr)
        return set(combinations(sorted_u, lim_neighbors)) | set(combinations(sorted_v, lim_neighbors))


class _ScoreMixin:
    """
    Base class for all score-based causal discovery estimators.

    Score-based causal discovery algorithms (e.g., HillClimbSearch, GES) work by
    searching through the space of possible DAGs and scoring each candidate structure
    using a scoring function (e.g., BIC, K2, BDeu).
    """

    def _legal_operations_dag(
        self,
        model: DAG,
        scoring_method: BaseStructureScore,
        tabu_list: deque[tuple[str, tuple[Hashable, Hashable]]],
        max_indegree: int,
        forbidden_edges: list[tuple[Hashable, Hashable]],
        required_edges: list[tuple[Hashable, Hashable]],
    ) -> Generator[tuple[tuple[str, tuple[Hashable, Hashable]], float]]:
        """Generates a list of legal (= not in tabu_list) graph modifications
        for a given model, together with their score changes. Possible graph modifications:
        (1) add, (2) remove, or (3) flip a single edge. For details on scoring
        see Koller & Friedman, Probabilistic Graphical Models, Section 18.4.3.3 (page 818).
        If a number `max_indegree` is provided, only modifications that keep the number
        of parents for each node below `max_indegree` are considered. A list of
        edges can optionally be passed as `forbidden_edges` or `required_edges` to exclude those
        edges or to force them to be present in the model, respectively.
        """

        # Step 0: Pre-compute structures that are constant
        tabu_list = set(tabu_list)
        descendants = {v: nx.descendants(model, v) for v in model.nodes()}
        edges = list(model.edges())
        edge_set = set(edges)
        reverse_edge_set = {(Y, X) for (X, Y) in edges}

        parents_cache = {v: tuple(model.get_parents(v)) for v in model.nodes()}
        current_score = {v: scoring_method.local_score(v, parents_cache[v]) for v in model.nodes()}

        prior_add = scoring_method.structure_prior_ratio("+")
        prior_remove = scoring_method.structure_prior_ratio("-")
        prior_flip = scoring_method.structure_prior_ratio("flip")

        # Step 1: Get all legal operations for adding edges. Sort the iteration order for reproducible runs.
        potential_new_edges = sorted(set(permutations(self.variables_, 2)) - edge_set - reverse_edge_set)

        for X, Y in potential_new_edges:
            # Adding X->Y creates a cycle iff Y already reaches X.
            if X in descendants[Y]:
                continue
            operation = ("+", (X, Y))
            if (operation not in tabu_list) and ((X, Y) not in forbidden_edges):
                old_parents = parents_cache[Y]
                new_parents = old_parents + (X,)
                if len(new_parents) <= max_indegree:
                    score_delta = scoring_method.local_score(Y, new_parents) - current_score[Y] + prior_add
                    yield (operation, score_delta)

        # Step 2: Get all legal operations for removing edges
        for X, Y in edges:
            operation = ("-", (X, Y))
            if (operation not in tabu_list) and ((X, Y) not in required_edges):
                old_parents = parents_cache[Y]
                new_parents = tuple(var for var in old_parents if var != X)
                score_delta = scoring_method.local_score(Y, new_parents) - current_score[Y] + prior_remove
                yield (operation, score_delta)

        # Step 3: Get all legal operations for flipping edges
        for X, Y in edges:
            # Flipping X->Y to Y->X creates a cycle iff some other child of X
            # already reaches Y (a path X -> C -> ... -> Y with C != Y).
            if any(Y in descendants[c] for c in model.successors(X) if c != Y):
                continue
            operation = ("flip", (X, Y))
            if (
                ((operation not in tabu_list) and ("flip", (Y, X)) not in tabu_list)
                and ((X, Y) not in required_edges)
                and ((Y, X) not in forbidden_edges)
            ):
                new_X_parents = parents_cache[X] + (Y,)
                new_Y_parents = tuple(var for var in parents_cache[Y] if var != X)
                if len(new_X_parents) <= max_indegree:
                    score_delta = (
                        scoring_method.local_score(X, new_X_parents)
                        + scoring_method.local_score(Y, new_Y_parents)
                        - current_score[X]
                        - current_score[Y]
                        + prior_flip
                    )
                    yield (operation, score_delta)


class _TreeSearchMixin:
    """
    Mixin class providing shared functionality for tree-based causal discovery
    algorithms (Chow-Liu and TAN).

    Provides static helpers for resolving the ``edge_weights_fn`` argument, reading the integer state codes of the data,
    computing pairwise edge weights, and constructing a directed spanning tree (DAG) from a weight matrix.  Both
    :class:`ChowLiu` and :class:`TAN` inherit from this mixin so that the shared logic lives in exactly one place.
    """

    _EDGE_WEIGHT_FNS = {
        "mutual_info": mutual_info_score,
        "adjusted_mutual_info": adjusted_mutual_info_score,
        "normalized_mutual_info": normalized_mutual_info_score,
    }

    @staticmethod
    def _resolve_edge_weights_fn(edge_weights_fn):
        """
        Resolve ``edge_weights_fn`` to a callable of the form ``fn(array, array)``.

        Accepts either one of the string shorthands in
        :attr:`_EDGE_WEIGHT_FNS` or a callable (returned unchanged). Anything
        else raises ``ValueError``.
        """
        if callable(edge_weights_fn):
            return edge_weights_fn
        try:
            return _TreeSearchMixin._EDGE_WEIGHT_FNS[edge_weights_fn]
        except (KeyError, TypeError):
            raise ValueError(
                f"edge_weights_fn should be one of {list(_TreeSearchMixin._EDGE_WEIGHT_FNS)}, "
                f"or a callable of the form fn(array, array). Got: {edge_weights_fn!r}"
            )

    @staticmethod
    def _get_state_codes(data):
        """
        Read the integer state codes for the columns of ``data``.

        Parameters
        ----------
        data : pd.DataFrame, pl.DataFrame, pa.Table, cudf.DataFrame, modin.pandas.DataFrame, np.ndarray, or nw.DataFrame
            Dataframe of categorical columns, where each column represents one variable.

        Returns
        -------
        codes : np.ndarray, shape (n_columns, n_samples)
            ``codes[i]`` holds the state of variable *i* in every sample, as the position of that state among the
            categories of its column.
        """
        if isinstance(data, nw.DataFrame):
            data = BaseCausalDiscovery._to_pandas(data)

        codes_list = []
        for col in data.columns:
            s = data[col]
            if hasattr(s, "cat") and hasattr(s.cat, "codes"):
                codes_list.append(s.cat.codes.to_numpy())
            else:
                codes_list.append(pd.Categorical(s).codes)
        return np.array(codes_list)

    @staticmethod
    def _get_weights(data, edge_weights_fn="mutual_info", n_jobs=-1, show_progress=True):
        """
        Compute the pairwise edge weight matrix.

        Parameters
        ----------
        data : pd.DataFrame, pl.DataFrame, pa.Table, cudf.DataFrame, modin.pandas.DataFrame, np.ndarray, or nw.DataFrame
            Dataframe or 2D array where each column represents one variable.

        edge_weights_fn : str or callable, default="mutual_info"
            Method to use for computing edge weights. Options are:

            - ``"mutual_info"``: Mutual Information Score.
            - ``"adjusted_mutual_info"``: Adjusted Mutual Information Score.
            - ``"normalized_mutual_info"``: Normalized Mutual Information Score.
            - A callable of the form ``fn(array, array) -> float``, called with the integer state codes of two
              variables as stored by pandas (``Series.cat.codes``, typically ``int8``).

        n_jobs : int, default=-1
            Number of jobs to run in parallel. ``-1`` means use all processors.

        show_progress : bool, default=True
            If ``True``, shows a progress bar.

        Returns
        -------
        weights : np.ndarray, shape (n_columns, n_columns)
            Symmetric matrix where ``weights[i, j]`` is the edge weight between
            variable *i* and variable *j*.
        """
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=[f"x{i}" for i in range(data.shape[1])])

        data = data if isinstance(data, nw.DataFrame) else nw.from_native(data, eager_only=True)

        edge_weights_fn = _TreeSearchMixin._resolve_edge_weights_fn(edge_weights_fn)

        n_vars = len(data.columns)
        codes = _TreeSearchMixin._get_state_codes(data)
        pbar = combinations(range(n_vars), 2)
        if show_progress and config.SHOW_PROGRESS:
            pbar = tqdm(pbar, total=(n_vars * (n_vars - 1) / 2), desc="Building tree")

        vals = Parallel(n_jobs=n_jobs)(delayed(edge_weights_fn)(codes[u], codes[v]) for u, v in pbar)
        weights = np.zeros((n_vars, n_vars))
        indices = np.triu_indices(n_vars, k=1)
        weights[indices] = vals
        weights.T[indices] = vals
        return weights

    @staticmethod
    def _create_tree_and_dag(weights, columns, root_node):
        """
        Build a DAG by computing the maximum spanning tree from a weight matrix
        and directing all edges away from ``root_node`` via BFS.

        Parameters
        ----------
        weights : np.ndarray, shape (n_columns, n_columns)
            Symmetric matrix where each element represents an edge weight.

        columns : list or array-like
            Names of the columns (and rows) of the weight matrix.

        root_node : str, int, or any hashable python object
            The root node of the tree structure.

        Returns
        -------
        model : pgmpy.base.DAG
            The estimated DAG rooted at ``root_node``.
        """
        G = nx.Graph()
        G.add_nodes_from(columns)
        G.add_weighted_edges_from(
            (columns[i], columns[j], weights[i, j]) for i, j in combinations(range(len(columns)), 2)
        )
        T = nx.maximum_spanning_tree(G)
        D = nx.bfs_tree(T, root_node)
        return DAG(D)
