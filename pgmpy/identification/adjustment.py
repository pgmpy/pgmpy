from pgmpy.base import ADMG, DAG, MAG, PDAG
from pgmpy.identification import BaseGraphicalIdentification
from pgmpy.utils.sets import _powerset


class Adjustment(BaseGraphicalIdentification):
    """
    Given a causal graph, finds the adjustment set.

    This class implements a few variants for computing adjustment sets for
    identifying the total causal effect of the variables in the `exposures`
    role on the variables in the `outcomes` role. Additionally, it provides methods to check if the
    current set of variables with role `adjustment` satisfy the backdoor
    criterion and to compute the backdoor adjustment formula.

    Parameters
    ----------
    variant: str
        The variant of backdoor identification to use. Default is 'minimal'.

        - 'all': Returns all adjustment sets. It checks every subset of the observed variables that are neither
          forbidden nor outcomes, so its run time grows exponentially with their number.
        - 'minimal': Returns a minimal adjustment set, i.e. one with no proper subset that is also an adjustment set.
          It is not necessarily the adjustment set with the fewest variables. It needs a single exposure and outcome.
        - 'minimal_variance': Returns the adjustment set for which estimators achieve minimal variance.

    Examples
    --------
    >>> from pgmpy.base import DAG
    >>> dag = DAG(
    ...     ebunch=[
    ...         ("x1", "y1"),
    ...         ("x1", "z1"),
    ...         ("z1", "z2"),
    ...         ("z2", "x2"),
    ...         ("y2", "z2"),
    ...     ],
    ...     roles={"exposures": "x1", "outcomes": "y1"},
    ... )
    >>> dag_with_adj, success = Adjustment(variant="minimal").identify(dag)
    >>> roles = dag_with_adj.get_role_dict()
    >>> roles["exposures"]
    ['x1']
    >>> roles["outcomes"]
    ['y1']
    >>> Adjustment(variant="minimal").validate(dag_with_adj)
    True

    References
    ----------
    - :footcite:t:`perkovic_2018`
    - :footcite:t:`witte_2022`
    """

    def __init__(self, variant="minimal"):
        self.variant = variant
        if self.variant in ("minimal", "all"):
            self.supported_graph_types = (DAG, PDAG, ADMG, MAG)
        elif self.variant == "minimal_variance":
            self.supported_graph_types = (DAG, PDAG)

    def _get_proper_backdoor_graph(self, causal_graph, inplace=False):
        """
        Returns a proper backdoor graph of the `causal_graph`.

        For a `causal_graph` with variable roles `exposures` and `outcomes`
        defined, returns it's proper backdoor graph. A proper backdoor graph is
        a graph which removes the first edge of every proper causal path from
        `exposures` to `outcomes`.

        Parameters
        ----------
        causal_graph: pgmpy.base.DAG, pgmpy.base.PDAG, pgmpy.base.ADMG, or pgmpy.base.MAG
            The causal graph for which the proper backdoor graph is to be computed.

        inplace: boolean
            If inplace is True, modifies the object itself. Otherwise returns
            a modified copy of self.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> from pgmpy.identification import Adjustment
        >>> dag = DAG(
        ...     ebunch=[
        ...         ("x1", "y1"),
        ...         ("x1", "z1"),
        ...         ("z1", "z2"),
        ...         ("z2", "x2"),
        ...         ("y2", "z2"),
        ...     ],
        ...     roles={"exposures": "x1", "outcomes": "y1"},
        ... )
        >>> dag_proper = Adjustment()._get_proper_backdoor_graph(dag, inplace=False)
        >>> list(dag_proper.edges())
        [('x1', 'z1'), ('z1', 'z2'), ('z2', 'x2'), ('y2', 'z2')]

        References
        ----------
        - :footcite:t:`perkovic_2018`
        """
        model = causal_graph if inplace else causal_graph.copy()
        proper_causal_path_nodes = causal_graph.get_proper_causal_path_nodes(
            exposures=causal_graph.get_role("exposures"), outcomes=causal_graph.get_role("outcomes")
        )
        for exposure in causal_graph.get_role("exposures"):
            for child in causal_graph.get_children(exposure):
                if child not in proper_causal_path_nodes:
                    continue
                if isinstance(causal_graph, DAG):
                    model.remove_edge(u=exposure, v=child)
                else:
                    model.remove_edge(u=exposure, v=child, edge_type="->")
        return model

    def _get_forbidden_nodes(self, causal_graph):
        """
        Returns the nodes that no adjustment set can contain.

        These are the exposures, the nodes on proper (possibly) causal paths, and the (possible) descendants of those
        nodes.

        Parameters
        ----------
        causal_graph: pgmpy.base.DAG, pgmpy.base.PDAG, pgmpy.base.ADMG, or pgmpy.base.MAG
            The causal graph with roles `exposures` and `outcomes`.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> from pgmpy.identification import Adjustment
        >>> dag = DAG(
        ...     [("X", "M"), ("M", "Y"), ("M", "D"), ("X", "W"), ("Z", "X"), ("Z", "Y")],
        ...     roles={"exposures": "X", "outcomes": "Y"},
        ... )
        >>> sorted(Adjustment()._get_forbidden_nodes(dag))
        ['D', 'M', 'X', 'Y']
        """
        exposures = causal_graph.get_role("exposures")
        proper_causal_path_nodes = causal_graph.get_proper_causal_path_nodes(
            exposures=exposures, outcomes=causal_graph.get_role("outcomes")
        )
        return set(exposures) | causal_graph.get_possible_descendants(nodes=proper_causal_path_nodes)

    def _identify(self, causal_graph):
        """
        Identify adjustment sets using the backdoor criterion.

        Parameters
        ----------
        causal_graph: DAG | PDAG | ADMG | MAG | PAG
            The causal graph for which the adjustment sets are to be identified.

        Returns
        -------
        causal_graph: DAG | PDAG | ADMG | MAG | PAG
            The causal graph with the identified adjustment set added as role `adjustment`.

        success: bool
            True if the identification was successful, False otherwise.
        """
        # Step 0: Drop any adjustment role that the input graph already has.
        causal_graph = causal_graph.without_role(role="adjustment")

        # Step 1: If variant = "minimal", use the algorithm from [1]. Get the
        #         proper backdoor graph and compute the adjustment set.
        if self.variant == "minimal":
            if len(causal_graph.get_role("exposures")) != 1:
                raise NotImplementedError("Backdoor identification is only implemented for single exposure variable.")
            if len(causal_graph.get_role("outcomes")) != 1:
                raise NotImplementedError("Backdoor identification is only implemented for single outcome variable.")

            exposure = causal_graph.get_role("exposures")[0]
            outcome = causal_graph.get_role("outcomes")[0]

            # Step 1.1: No set can block an edge from the outcome into the exposure.
            if outcome in causal_graph.get_parents(nodes=exposure):
                return causal_graph, False

            # Step 1.2: No adjustment set exists if the graph is not amenable.
            if not causal_graph.is_amenable(exposures=[exposure], outcomes=[outcome]):
                return causal_graph, False

            # Step 1.3: Find a minimal d-separator without forbidden nodes in the proper backdoor graph of a DAG with
            #           the same separation statements.
            dag = causal_graph if isinstance(causal_graph, DAG) else causal_graph.to_dag()
            backdoor_graph = self._get_proper_backdoor_graph(dag, inplace=False)
            adjustment_set = backdoor_graph.minimal_dseparator(
                start=exposure, end=outcome, exclude=self._get_forbidden_nodes(causal_graph)
            )

            if adjustment_set is None:
                return causal_graph, False
            else:
                return (
                    causal_graph.with_role("adjustment", adjustment_set, inplace=False),
                    True,
                )

        # Step 2: If variant = "minimal_variance", use the algorithm from [2].
        #         O(X, Y, G) = pa(cn(X, Y, G), G) \ forb(X, Y, G)
        elif self.variant == "minimal_variance":
            raise NotImplementedError("Backdoor identification with minimal variance is not implemented yet.")

        # Step 3: If variant = "all", iterate over all possible sets of adjustment
        #         variables, and return all that are valid.
        elif self.variant == "all":
            # Step 3.1: No adjustment set exists if the graph is not amenable.
            if not causal_graph.is_amenable(
                exposures=causal_graph.get_role("exposures"), outcomes=causal_graph.get_role("outcomes")
            ):
                return [], False

            # Step 3.2: The candidates are the observed variables that are neither forbidden nor outcomes.
            candidates = (
                set(causal_graph.observed)
                - self._get_forbidden_nodes(causal_graph)
                - set(causal_graph.get_role("outcomes"))
            )

            valid_adj_graphs = []
            for s in _powerset(sorted(candidates, key=str)):
                adj_causal_graph = causal_graph.with_role("adjustment", s, inplace=False)
                if self.validate(causal_graph=adj_causal_graph):
                    valid_adj_graphs.append(adj_causal_graph)

            return valid_adj_graphs, len(valid_adj_graphs) > 0

    def _validate(self, causal_graph):
        """
        Checks if the `adjustment` set satisfies the adjustment criterion for `exposures` and `outcomes`.

        The graph must be amenable, and the set must contain no forbidden node and must d-separate (m-separate on
        ADMGs and MAGs) the exposures from the outcomes in the proper backdoor graph. A PDAG must be a CPDAG or a
        maximally oriented PDAG, and the separation is checked in a DAG that it represents.

        Parameters
        ----------
        causal_graph: DAG | PDAG | ADMG | MAG | PAG
            The causal graph to validate.

        Returns
        -------
        bool:
            True if the `adjustment` set is valid, False otherwise.

        Raises
        ------
        ValueError
            If the `adjustment` set contains an exposure or an outcome.

        References
        ----------
        - :footcite:t:`perkovic_2018`
        - :footcite:t:`vanderzander_2019`
        - :footcite:t:`witte_2022`
        """
        exposures = causal_graph.get_role("exposures")
        outcomes = causal_graph.get_role("outcomes")
        adjustment_vars = causal_graph.get_role("adjustment")

        # Step 1: The adjustment set must not contain an exposure or an outcome.
        for role in ("exposures", "outcomes"):
            overlap = set(adjustment_vars).intersection(causal_graph.get_role(role))
            if overlap:
                raise ValueError(
                    f"Variables {sorted(overlap, key=str)} have both the `adjustment` and the `{role}` role. An "
                    f"adjustment set must not contain any {role}."
                )

        # Step 2: The graph must be amenable relative to the exposures and outcomes.
        if not causal_graph.is_amenable(exposures=exposures, outcomes=outcomes):
            return False

        # Step 3: The adjustment set must not contain a forbidden node.
        if self._get_forbidden_nodes(causal_graph).intersection(adjustment_vars):
            return False

        # Step 4: The adjustment set must d-separate (m-separate) every exposure from every outcome in the proper
        #         backdoor graph. On a PDAG, use a DAG that it represents.
        separation_graph = causal_graph.to_dag() if isinstance(causal_graph, PDAG) else causal_graph
        backdoor_graph = self._get_proper_backdoor_graph(separation_graph, inplace=False)
        for exposure in exposures:
            for outcome in outcomes:
                if isinstance(backdoor_graph, DAG):
                    separated = not backdoor_graph.is_dconnected(start=exposure, end=outcome, observed=adjustment_vars)
                else:
                    separated = backdoor_graph.is_mseparated(u=exposure, v=outcome, conditioning_set=adjustment_vars)
                if not separated:
                    return False
        return True
