from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph


class TimeseriesPDAG(_TimeSeriesCoreGraph):
    """
    A class representing a Partially Directed Acyclic Graph (PDAG) over a stationary time series.

    The equivalence-class counterpart of :class:`~pgmpy.base.TimeseriesDAG`. It holds directed (``"->"``) edges and
    undirected (``"--"``) ones: contemporaneous links that a causal discovery algorithm such as PCMCI+ could not
    orient are kept as undirected edges, and tigramite's unoriented mark ``"o-o"`` is read as ``"--"``. Only a
    contemporaneous link can be undirected: time orients a lagged one, so a lagged ``"--"`` is refused.

    Built on :class:`~pgmpy.base._timeseriesbase._TimeSeriesCoreGraph`, restricted to directed and undirected edges
    via ``SUPPORTED_EDGE_TYPES``.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges of the form ``(u, v, edge_type)`` with ``edge_type`` one of ``"->"``, ``"<-"``, ``"--"``. Each
        endpoint is a ``(variable, time)`` pair, or a bare variable name for time 0.

    tau_max : int, optional (default: None)
        The maximum lag the graph accepts. If None, it is the largest lag among the stored nodes.

    latents : set, default=set()
        Set of latent (unobserved) variables. Each item is a ``(variable, time)`` pair, or a bare variable name,
        which marks every stored node of that variable.

    exposures, outcomes : set, default=set()
        Treatment / response variables (causal-analysis roles), given as for `latents`.

    roles : dict, optional (default: None)
        A mapping of role name to node(s); equivalent to calling ``with_role`` for each entry.

    Examples
    --------
    >>> from pgmpy.base import TimeseriesPDAG
    >>> G = TimeseriesPDAG(edge_list=[(("A", 0), ("B", 0), "--"), (("A", -1), ("B", 0), "->")])
    >>> sorted(G.get_edges(lag_relative=True))
    [('A', 'B', 0, '--'), ('A', 'B', 1, '->')]
    >>> G.get_edges(lag=0, lag_relative=True)
    [('A', 'B', 0, '--')]

    tigramite's unoriented contemporaneous mark is read as an undirected edge.

    >>> import numpy as np
    >>> adj = np.full((2, 2, 1), "", dtype="<U3")
    >>> adj[0, 1, 0] = adj[1, 0, 0] = "o-o"
    >>> TimeseriesPDAG.from_adjacency(adj, variables=["A", "B"]).get_edges(lag_relative=True)
    [('A', 'B', 0, '--')]
    """

    SUPPORTED_EDGE_TYPES = frozenset(["->", "<-", "--"])
