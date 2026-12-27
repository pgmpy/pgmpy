from collections.abc import Callable
from itertools import combinations

import pandas as pd
from sklearn.base import clone

from pgmpy.base import PAG
from pgmpy.causal_discovery import ExpertKnowledge
from pgmpy.causal_discovery._base import BaseCausalDiscovery, _ConstraintMixin
from pgmpy.ci_tests import IndependenceMatch, get_ci_test


class FCI(_ConstraintMixin, BaseCausalDiscovery):
    """
    The Fast Causal Inference (FCI) algorithm for causal discovery with latent confounders.

    FCI learns a Partial Ancestral Graph (PAG) from data that may have unobserved common causes. It builds the skeleton
    like :class:`~pgmpy.causal_discovery.PC`, orients the unshielded colliders, removes the edges whose endpoints are
    separated by a subset of their Possible-D-SEP sets, orients the colliders of the final skeleton and then applies
    the orientation rules of :meth:`pgmpy.base.PAG.apply_orientation_rules`. The rules assume that there is no
    selection bias.

    Expert knowledge is applied with :meth:`pgmpy.causal_discovery.ExpertKnowledge.apply_to` after the colliders are
    oriented. A forbidden edge ``(u, v)``, including those implied by ``temporal_order``, ``search_space`` and
    ``root_nodes``, puts an arrowhead at ``u``, since ``u`` is then not an ancestor of ``v``. A required edge ``(u, v)``
    is kept and oriented as ``u -> v``, unless a collider put an arrowhead at ``u``: it is then left unchanged with a
    warning. A pair forbidden in both directions is not adjacent.

    Parameters
    ----------
    variant : str, default="parallel"
        The variant of the skeleton search, as in :class:`~pgmpy.causal_discovery.PC`: ``"orig"``, ``"stable"`` or
        ``"parallel"`` (a parallel version of ``"stable"``).

    ci_test : str or callable, default=None
        The conditional independence (CI) test to use. This can be any of the CI tests implemented in
        :mod:`pgmpy.ci_tests` or a custom function that follows the signature of the built-in CI tests. If None, the
        appropriate CI test is chosen based on the data type.

    significance_level : float, default=0.01
        The p-value threshold for the CI tests. If the p-value of a test is greater than or equal to
        `significance_level`, the variables are considered independent.

    max_cond_vars : int, default=5
        The maximum number of conditional variables in a CI test.

    orient_rule : str or None, default=None
        The rule for deciding which unshielded triples ``X - Z - Y`` are colliders, as in
        :class:`~pgmpy.causal_discovery.PC`. Colliders that disagree on an edge make it bidirected.

        - ``None``: ``Z`` is a collider if it is not in the separating set of ``X`` and ``Y``.
        - ``"pvalue"``: ``X`` and ``Y`` are tested given every subset of their neighbors, and ``Z`` is a collider if
          the maximum p-value over the subsets without ``Z`` exceeds the maximum over the subsets with ``Z``.
        - ``"effect"``: Same as ``"pvalue"`` but with effect sizes.

        Rule 4 of the orientation rules always uses the separating sets.

    expert_knowledge : :class:`pgmpy.causal_discovery.ExpertKnowledge`, optional
        Expert knowledge to use in the causal graph construction (see the note above).

    n_jobs : int, default=-1
        The number of jobs to run in parallel. This is only used when `variant="parallel"`.

    show_progress : bool, default=True
        If True, shows a progress bar while learning the skeleton.

    Attributes
    ----------
    causal_graph_ : :class:`~pgmpy.base.PAG`
        The learned PAG.

    adjacency_matrix_ : pd.DataFrame
        The endpoint marks of `causal_graph_` in pcalg's ``amat.pag`` encoding: the entry in row ``u`` and column ``v``
        is the mark at ``v`` (0 for no edge, 1 for a circle, 2 for an arrowhead and 3 for a tail).

    skeleton_ : networkx.Graph
        The skeleton of `causal_graph_`.

    separating_sets_ : dict
        The separating set of each non-adjacent pair of nodes, keyed by ``frozenset((u, v))``.

    ci_test_ : BaseCITest or callable
        The CI test used for learning, resolved from ``ci_test``. If ``independencies`` are passed to ``fit``, an
        :class:`~pgmpy.ci_tests.IndependenceMatch` over them instead.

    n_features_in_ : int
        The number of features in the data used to learn the causal graph.

    feature_names_in_ : np.ndarray
        The feature names in the data used to learn the causal graph.

    Examples
    --------
    Simulate data from ``A -> B <- L -> C <- D`` and drop the latent confounder ``L``:

    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> A, D, L = rng.normal(size=(3, 5000))
    >>> data = pd.DataFrame(
    ...     {"A": A, "B": A + L + rng.normal(size=5000), "C": D + L + rng.normal(size=5000), "D": D}
    ... )

    FCI finds the confounding of ``B`` and ``C`` as a bidirected edge:

    >>> from pgmpy.causal_discovery import FCI
    >>> fci = FCI(ci_test="fisher_z", show_progress=False).fit(data)
    >>> sorted(fci.causal_graph_.get_edges(data=True))
    [('A', 'B', 'o>'), ('B', 'C', '<>'), ('D', 'C', 'o>')]

    References
    ----------
    - :footcite:t:`spirtes_glymour_scheines_2001`
    - :footcite:t:`zhang_2008_completeness`
    - :footcite:t:`colombo_maathuis_2014`
    """

    _tags = {
        "name": "fci",
        "data_types": ["discrete", "continuous", "mixed"],
        "identifiable_graph": "pag",
        "requires_target": False,
        "capability:multivariate": True,
        "capability:missing_values": False,
        "capability:expert_knowledge": ["forbidden_edges", "required_edges", "search_space", "temporal_order"],
        "assumption:causal_sufficiency": False,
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
        variant: str = "parallel",
        ci_test: str | Callable | None = None,
        significance_level: float = 0.01,
        max_cond_vars: int = 5,
        orient_rule: str | None = None,
        expert_knowledge: ExpertKnowledge | None = None,
        n_jobs: int = -1,
        show_progress: bool = True,
    ):
        self.variant = variant
        self.ci_test = ci_test
        self.significance_level = significance_level
        self.max_cond_vars = max_cond_vars
        self.orient_rule = orient_rule
        self.expert_knowledge = expert_knowledge
        self.n_jobs = n_jobs
        self.show_progress = show_progress

    def _fit(self, X: pd.DataFrame, independencies=None):
        """
        Learns the PAG from `X`, or from `independencies` if given.

        Parameters
        ----------
        X : pd.DataFrame
            The data to learn the causal structure from.

        independencies : pgmpy.independencies.Independencies, optional
            Independence assertions that replace the CI test.

        Returns
        -------
        self : pgmpy.causal_discovery.FCI
            Returns the instance with the fitted attributes.
        """
        # Step 1: Resolve the CI test and the expert knowledge.
        if independencies is not None:
            self.ci_test_ = IndependenceMatch(independencies=independencies)
        else:
            self.ci_test_ = get_ci_test(test=self.ci_test, data=X)
        expert_knowledge = ExpertKnowledge() if self.expert_knowledge is None else clone(self.expert_knowledge)
        expert_knowledge.fit(X)

        # Step 2: Build the skeleton.
        self.skeleton_, self.separating_sets_ = self._build_skeleton(
            data=X,
            variant=self.variant,
            ci_test=self.ci_test_,
            significance_level=self.significance_level,
            max_cond_vars=self.max_cond_vars,
            expert_knowledge=expert_knowledge,
            n_jobs=self.n_jobs,
            show_progress=self.show_progress,
        )

        # Step 3: Orient the colliders of the skeleton. The Possible-D-SEP sets are computed on this PAG.
        pag = self._orient_colliders()

        # Step 4: Remove each edge u - v whose endpoints are separated by a subset of Possible-D-SEP(u) that is not a
        #         subset of the neighbors of u, testing the smaller subsets first.
        required_pairs = set()
        for edge in expert_knowledge.required_edges_:
            required_pairs.add(frozenset(edge))
        for u in X.columns:
            possible_dsep = pag.get_possible_dsep(node=u)
            neighbors = list(self.skeleton_.neighbors(u))
            for v in neighbors:
                if frozenset((u, v)) in required_pairs:
                    continue
                candidates = []
                for node in X.columns:
                    if node in possible_dsep and node != v:
                        candidates.append(node)
                size = 0
                while self.skeleton_.has_edge(u, v) and size < min(len(candidates), self.max_cond_vars):
                    size += 1
                    for separating_set in combinations(candidates, size):
                        if set(separating_set) <= set(neighbors):
                            continue
                        if self.ci_test_(X=u, Y=v, Z=list(separating_set), significance_level=self.significance_level):
                            self.skeleton_.remove_edge(u, v)
                            self.separating_sets_[frozenset((u, v))] = separating_set
                            break

        # Step 5: Orient the colliders of the final skeleton.
        pag = self._orient_colliders()

        # Step 6: Apply the expert knowledge to the circle endpoints.
        expert_knowledge.apply_to(pag)

        # Step 7: Orient the remaining circle endpoints with the orientation rules.
        pag.apply_orientation_rules(separating_sets=self.separating_sets_, inplace=True)

        self.causal_graph_ = pag
        self.adjacency_matrix_ = pag.to_adjacency(encoding="pcalg", nodelist=list(X.columns))
        return self

    def _orient_colliders(self) -> PAG:
        """
        Returns the PAG of ``skeleton_`` with ``o-o`` edges and each collider ``(u, v, w)`` found by ``_get_colliders``
        oriented as ``u *-> w <-* v``.

        The other endpoints are kept, so colliders that disagree on an edge make it bidirected.
        """
        pag = PAG()
        pag.add_nodes_from(nodes_for_adding=self.skeleton_.nodes())
        pag.add_edges_from(edge_list=[(u, v, "oo") for u, v in self.skeleton_.edges()])
        for u, v, w in self._get_colliders():
            pag.set_marker(u=u, v=w, marker=">")
            pag.set_marker(u=v, v=w, marker=">")
        return pag
