import networkx as nx

from pgmpy.base import DAG
from pgmpy.identification import Adjustment, BaseGraphicalIdentification
from pgmpy.utils.sets import _powerset


class Frontdoor(BaseGraphicalIdentification):
    """
    Given a causal graph, finds the set of variables satisfying frontdoor criterion.

    Given a causal graph with `exposures` and `outcomes` roles specified, the
    `FrontdoorIdentification` class provides methods to find the set of variables
    satisfying the frontdoor criterion with respect to `exposures` and `outcomes` in
    the causal graph.

    Parameters
    ----------
    variant: all | None
        If all, returns all possible frontdoor identification causal graphs.
        If None, returns one at random.

    Examples
    --------
    >>> from pgmpy.base import DAG
    >>> dag = DAG(
    ...     ebunch=[
    ...         ("X", "M"),
    ...         ("M", "Y"),
    ...         ("U", "X"),
    ...         ("U", "Y"),
    ...     ],
    ...     roles={"exposures": "X", "outcomes": "Y"},
    ... )
    >>> dag_with_adj, is_identified = Frontdoor().identify(dag)
    >>> dict(sorted(dag_with_adj.get_role_dict().items()))
    {'exposures': ['X'], 'frontdoor': ['M'], 'outcomes': ['Y']}
    >>> Frontdoor().validate(dag_with_adj)
    True
    """

    def __init__(self, variant=None):
        self.supported_graph_types = (DAG,)
        self.variant = variant

    def _identify(self, causal_graph):
        exposure = causal_graph.get_role("exposures")
        outcome = causal_graph.get_role("outcomes")

        possible_frontdoor_vars = set(causal_graph.observed) - set(exposure) - set(outcome)

        valid_frontdoor_graphs = []
        for s in _powerset(possible_frontdoor_vars):
            updated_causal_graph = causal_graph.with_role("frontdoor", s, inplace=False)
            if self.validate(updated_causal_graph):
                if self.variant is None:
                    return updated_causal_graph, True
                elif self.variant == "all":
                    valid_frontdoor_graphs.append(updated_causal_graph)
        if len(valid_frontdoor_graphs) > 0:
            return valid_frontdoor_graphs, True
        else:
            return causal_graph, False

    @staticmethod
    def _is_valid_adjustment_set(causal_graph, X, Y, Z):
        causal_graph_copy = causal_graph.copy()
        causal_graph_copy.without_role("exposures", inplace=True)
        causal_graph_copy.without_role("outcomes", inplace=True)
        causal_graph_copy.without_role("adjustment", inplace=True)

        causal_graph_copy.with_role("exposures", X, inplace=True)
        causal_graph_copy.with_role("outcomes", Y, inplace=True)
        causal_graph_copy.with_role("adjustment", Z, inplace=True)

        return Adjustment().validate(causal_graph_copy)

    def _validate(self, causal_graph):
        """Checks the front-door criterion for the `frontdoor` role relative to all the exposures and outcomes."""
        exposures = causal_graph.get_role("exposures")
        outcomes = causal_graph.get_role("outcomes")
        Z = causal_graph.get_role("frontdoor")

        # Step 1: There is a directed path from the exposures to the outcomes, and Z intercepts every such path.
        has_directed_path = False
        for exposure in exposures:
            for path in nx.all_simple_paths(causal_graph, source=exposure, target=outcomes):
                if not set(path) & set(Z):
                    return False
                has_directed_path = True
        if not has_directed_path:
            return False

        # Step 2: There is no unblocked backdoor path from the exposures to Z.
        if not self._is_valid_adjustment_set(causal_graph, X=exposures, Y=Z, Z=set()):
            return False

        # Step 3: The exposures block every backdoor path from Z to the outcomes.
        return self._is_valid_adjustment_set(causal_graph, X=Z, Y=outcomes, Z=exposures)
