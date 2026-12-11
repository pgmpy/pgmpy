from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph


class TimeseriesDAG(_TimeSeriesCoreGraph):
    """
    A class representing a Directed Acyclic Graph (DAG) over a stationary time series.

    Every node is a ``(variable, time)`` pair and every edge is directed (``"->"``). The same structure repeats at
    every time step, so each link is stored once, with its lag. The graph is acyclic: a cycle within one time step is
    refused, and a lagged edge always points forward in time.

    Built on :class:`~pgmpy.base._timeseriesbase._TimeSeriesCoreGraph`, restricted to directed edges via
    ``SUPPORTED_EDGE_TYPES``. A structure whose contemporaneous links are not all oriented is a
    :class:`~pgmpy.base.TimeseriesPDAG`.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges of the form ``(u, v, edge_type)`` with ``edge_type`` one of ``"->"``, ``"<-"``. Each endpoint is a
        ``(variable, time)`` pair, or a bare variable name for time 0.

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
    >>> from pgmpy.base import TimeseriesDAG
    >>> edges = [(("A", -1), ("A", 0), "->"), (("A", -2), ("B", 0), "->"), (("A", 0), ("B", 0), "->")]
    >>> G = TimeseriesDAG(edge_list=edges)
    >>> G.tau_max
    2
    >>> sorted(G.get_edges(lag_relative=True))
    [('A', 'A', 1, '->'), ('A', 'B', 0, '->'), ('A', 'B', 2, '->')]
    >>> G.get_parents_by_lag("B")
    {0: ['A'], 2: ['A']}

    A tigramite array decodes directly when every link in it is directed (``"-->"``). An unoriented ``"o-o"`` link,
    which PCMCI and PCMCI+ return for contemporaneous links they cannot orient, is refused: read such an array into a
    :class:`~pgmpy.base.TimeseriesPDAG` instead.

    >>> import numpy as np
    >>> adj = np.full((2, 2, 2), "", dtype="<U3")
    >>> adj[0, 1, 1] = "-->"
    >>> TimeseriesDAG.from_adjacency(adj, variables=["A", "B"]).get_edges(lag_relative=True)
    [('A', 'B', 1, '->')]
    """

    SUPPORTED_EDGE_TYPES = frozenset(["->", "<-"])
