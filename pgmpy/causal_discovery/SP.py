from collections.abc import Callable
from itertools import islice, permutations
from math import factorial

import networkx as nx
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from pgmpy import config
from pgmpy.base import DAG
from pgmpy.causal_discovery._base import BaseCausalDiscovery
from pgmpy.ci_tests import get_ci_test


class SP(BaseCausalDiscovery):
    """
    The Sparsest Permutation (SP) algorithm exhaustively searches over all permutations of the variables. For each
    permutation, it constructs the corresponding minimal independence map (I-MAP) using conditional independence tests
    and returns either that DAG or its PDAG representation, depending on `return_type`.

    The algorithm is statistically consistent under the Sparsest Markov Representation (SMR) assumption, which is weaker
    than the restricted faithfulness assumption required by many constraint-based methods.

    Parameters
    ----------
    ci_test : str or callable, default=None
        Conditional independence test to use for constructing the minimal I-MAP. This can be any of the CI test
        implemented in :mod:`pgmpy.ci_tests` or a custom function that follows the signature of the built-in CI tests.

        If None, the appropriate CI test will be chosen based on the data type.

    significance_level : float, default=0.01
        Significance level used by the conditional independence test.

    max_iter : int or None, default=None
        Maximum number of permutations to evaluate. If None, all possible permutations are considered.

    return_type : str, default='dag'
        The type of graph to return. Options are:

        - 'dag': Returns a directed acyclic graph (DAG).
        - 'pdag': Returns a partially directed acyclic graph (PDAG).

    show_progress : bool, default=True
        If True, shows a progress bar while learning the causal structure.

    rng : int, numpy.random.Generator or None, default=None
        Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the operating
        system, so results are not reproducible. It shuffles the variables before searching over permutations.

    variant : str, default='exhaustive'
        Which search to run. Options are:

        - 'exhaustive': Evaluates every permutation, as in the original SP algorithm.
        - 'greedy': Runs the Greedy Sparsest Permutation (GSP) algorithm. It starts from a random ordering, builds its
          minimal I-MAP, and then moves to sparser I-MAPs by reversing covered edges and rebuilding the I-MAP for the
          resulting ordering. It searches a bounded number of orderings per restart, so it scales to graphs where
          enumerating permutations is impractical.

    search_depth : int, default=4
        Maximum number of moves without a strict improvement in the edge count before the greedy search restarts from a
        new random ordering. Only used when ``variant='greedy'``.

    n_runs : int, default=10
        Number of random restarts for the greedy search. Only used when ``variant='greedy'``.

    Attributes
    ----------
    causal_graph_ : DAG or PDAG
        The learned causal graph as a directed acyclic graph (DAG) or partially directed acyclic graph (PDAG).

    adjacency_matrix_ : pd.DataFrame
        Adjacency matrix representation of the learned causal graph.

    optimal_permutations_ : list[tuple]
        The orderings the search found with the minimum number of edges. With ``variant='exhaustive'`` these are every
        permutation that reaches that minimum. With ``variant='greedy'`` they are the best orderings reached by the
        restarts, so they are a sample rather than the complete set.

    ci_test_ : BaseCITest or callable
        The CI test used for learning, resolved from ``ci_test``.

    n_features_in_ : int
        The number of features in the data used to learn the causal graph.

    feature_names_in_ : np.ndarray
        The feature names in the data used to learn the causal graph.

    Examples
    --------
    Simulate some data to use for causal discovery:

    >>> from pgmpy.example_models import load_model
    >>> model = load_model("bnlearn/cancer")
    >>> df = model.simulate(n_samples=1000, rng=42)

    Use the SP algorithm to learn the causal structure from data:

    >>> from pgmpy.causal_discovery import SP
    >>> sp = SP(ci_test="chi_square")
    >>> sp.fit(df)
    SP(ci_test='chi_square')
    >>> sp.causal_graph_  # doctest: +ELLIPSIS
    <pgmpy.base.DAG.DAG object at 0x...>
    >>> sp.n_features_in_
    5

    References
    ----------
    - :footcite:t:`raskutti2019learningdirectedacyclicgraphs`
    - :footcite:t:`solus2021consistencyguaranteesgreedypermutation`
    """

    _tags = {
        "name": "sp",
        "data_types": ["discrete", "continuous", "mixed"],
        "identifiable_graph": "cpdag",
        "requires_target": False,
        "capability:multivariate": True,
        "capability:expert_knowledge": [],
        "assumption:causal_sufficiency": True,
        "assumption:acyclicity": True,
        "assumption:faithfulness": False,
        "assumption:linearity": False,
        "assumption:additive_noise": False,
        "assumption:gaussian_noise": False,
        "assumption:non_gaussian_noise": False,
        "assumption:low_noise": False,
    }

    def __init__(
        self,
        ci_test: str | Callable | None = None,
        significance_level: float = 0.01,
        max_iter: int | None = None,
        return_type: str = "dag",
        show_progress: bool = True,
        *,
        rng: int | np.random.Generator | None = None,
        variant: str = "exhaustive",
        search_depth: int = 4,
        n_runs: int = 10,
    ):
        self.ci_test = ci_test
        self.significance_level = significance_level
        self.max_iter = max_iter
        self.return_type = return_type
        self.show_progress = show_progress
        self.rng = rng
        self.variant = variant
        self.search_depth = search_depth
        self.n_runs = n_runs

    def _build_imap_edges(
        self,
        permutation: tuple[str, ...],
        n_edge_limit: int | float = np.inf,
    ) -> list[tuple[str, str]] | None:
        """
        Construct the edges of the minimal I-MAP for a given variable ordering.

        For each variable in the permutation (skipping the first, which has no predecessors and therefore contributes no
        edges), every preceding variable is considered as a candidate parent. An edge is added from a predecessor to the
        current variable if the two variables are conditionally dependent given all other predecessors of the current
        variable.

        Parameters
        ----------
        permutation : tuple of str
            A permutation of the variable names.

        n_edge_limit : int, default=np.inf
            Maximum number of edges allowed during construction. Returns None if the edge count exceeds this value,
            enabling early pruning of unpromising permutations.

        Returns
        -------
        list[tuple[str, str]] or None
            The edges of the minimal I-MAP, or None if the search was aborted early because `n_edge_limit` was exceeded.
        """
        edges = []

        for node_idx in range(1, len(permutation)):
            node = permutation[node_idx]
            predecessors = permutation[:node_idx]
            for predecessor in predecessors:
                conditioning_nodes = (p for p in predecessors if p != predecessor)
                independent = self.ci_test_(
                    X=predecessor,
                    Y=node,
                    Z=conditioning_nodes,
                    significance_level=self.significance_level,
                )
                if not independent:
                    edges.append((predecessor, node))
                    if len(edges) > n_edge_limit:
                        return None

        return edges

    def _reverse_if_covered(self, graph: DAG, u: str, v: str) -> DAG | None:
        """
        Reverse the edge ``u -> v`` if it is covered, i.e. if the parents of ``u`` are the parents of ``v`` with
        ``u`` removed.

        Reversing a covered edge yields a graph that is Markov equivalent to ``graph``, which makes the reversal a
        candidate move for the greedy search over sparse I-MAPs.

        Parameters
        ----------
        graph : DAG
            The graph containing the edge ``u -> v``.

        u : str
            Tail of the edge to reverse.

        v : str
            Head of the edge to reverse.

        Returns
        -------
        DAG or None
            A copy of ``graph`` with the edge reversed, or None if the edge is not covered.
        """
        if set(graph.predecessors(u)) != set(graph.predecessors(v)) - {u}:
            return None

        reversed_graph = graph.copy()
        reversed_graph.remove_edge(u, v)
        reversed_graph.add_edge(v, u)
        return reversed_graph

    def _fit(self, X: pd.DataFrame):
        """
        The fitting procedure for the SP algorithm.

        Parameters
        ----------
        X : pandas.DataFrame
            The data to learn the causal structure from.

        Returns
        -------
        self : pgmpy.causal_discovery.SP
            Returns the instance with the fitted attributes.
        """
        # Step 0: Check inputs
        if self.variant not in ("exhaustive", "greedy"):
            raise ValueError(f"variant must be one of: exhaustive, greedy. Got: {self.variant}")
        if self.return_type.lower() not in ("dag", "pdag"):
            raise ValueError(f"return_type must be one of: dag, pdag. Got: {self.return_type}")

        if self.variant == "greedy":
            if self.max_iter is not None:
                raise ValueError(
                    "max_iter is only used by the exhaustive variant. Use search_depth and n_runs for the greedy "
                    f"variant, got max_iter={self.max_iter}."
                )
            if self.search_depth < 1:
                raise ValueError(f"search_depth must be at least 1, got: {self.search_depth}.")
            if self.n_runs < 1:
                raise ValueError(f"n_runs must be at least 1, got: {self.n_runs}.")
        elif self.max_iter is not None and self.max_iter < 1:
            raise ValueError(f"max_iter must be at least 1 to evaluate at least one permutation, got {self.max_iter}.")

        # Step 1: Initialize variables and data structures.
        self.ci_test_ = get_ci_test(test=self.ci_test, data=X)
        nodes = list(self.feature_names_in_)

        rng = np.random.default_rng(self.rng)
        rng.shuffle(nodes)

        # Step 2: Search over orderings.
        min_edges = np.inf
        best_ordering = None
        best_edges = None
        optimal_permutations = []

        if self.variant == "greedy":
            for _ in tqdm(
                range(self.n_runs),
                desc="Searching over permutations",
                disable=not (self.show_progress and config.SHOW_PROGRESS),
            ):
                shuffled_nodes = list(nodes)
                rng.shuffle(shuffled_nodes)
                permutation = tuple(shuffled_nodes)
                edges = self._build_imap_edges(permutation)

                steps_without_improvement = 0
                while steps_without_improvement < self.search_depth:
                    graph = DAG()
                    graph.add_nodes_from(nodes)
                    graph.add_edges_from(edges)

                    covered_edges = [
                        (u, v)
                        for u, v in graph.edges()
                        if set(graph.predecessors(u)) == set(graph.predecessors(v)) - {u}
                    ]
                    if not covered_edges:
                        break

                    u, v = covered_edges[rng.integers(len(covered_edges))]
                    reversed_graph = self._reverse_if_covered(graph, u, v)
                    candidate_permutation = tuple(nx.topological_sort(reversed_graph))

                    candidate_edges = self._build_imap_edges(candidate_permutation, n_edge_limit=len(edges))
                    if candidate_edges is None:
                        steps_without_improvement += 1
                        continue

                    if len(candidate_edges) < len(edges):
                        steps_without_improvement = 0
                    else:
                        steps_without_improvement += 1
                    permutation = candidate_permutation
                    edges = candidate_edges

                n_edges = len(edges)
                if n_edges < min_edges:
                    min_edges = n_edges
                    best_ordering = permutation
                    best_edges = edges
                    optimal_permutations = [permutation]
                elif n_edges == min_edges and permutation not in optimal_permutations:
                    optimal_permutations.append(permutation)
        else:
            max_permutations = factorial(len(nodes))
            n_iterations = min(self.max_iter, max_permutations) if self.max_iter is not None else max_permutations
            permutation_iter = islice(permutations(nodes), n_iterations)

            for permutation in tqdm(
                permutation_iter,
                total=n_iterations,
                desc="Searching over permutations",
                disable=not (self.show_progress and config.SHOW_PROGRESS),
            ):
                edges = self._build_imap_edges(
                    permutation,
                    n_edge_limit=min_edges,
                )
                if edges is None:
                    continue

                n_edges = len(edges)

                # If new graph with minimum edges is found, it restarts the list of optimal permutations
                if n_edges < min_edges:
                    min_edges = n_edges
                    best_ordering = permutation
                    best_edges = edges
                    optimal_permutations = [permutation]
                # If the graph is tied with current minimum, it adds it to the list
                elif n_edges == min_edges:
                    optimal_permutations.append(permutation)

        self.optimal_permutations_ = optimal_permutations

        # Step 3: Construct the DAG using the optimal permutation and assign attributes.
        current_model = DAG()
        current_model.add_nodes_from(best_ordering)
        current_model.add_edges_from(best_edges)

        if self.return_type.lower() == "dag":
            self.causal_graph_ = current_model
        elif self.return_type.lower() == "pdag":
            self.causal_graph_ = current_model.to_pdag()

        self.adjacency_matrix_ = self.causal_graph_.to_adjacency(
            encoding="binary", nodelist=list(self.causal_graph_.nodes())
        )

        return self
