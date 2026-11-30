from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph


class TimeseriesDAG(_TimeSeriesCoreGraph):
    """
    Directed acyclic graph over a stationary time series.

    Each endpoint is a ``(variable, time)`` pair and only the lag between the endpoints of an edge is stored, so
    the caller's time convention stops mattering at the boundary: ``(("A", -1), ("B", 0), "->")`` and
    ``(("A", 0), ("B", 1), "->")`` are the same link. See
    :class:`~pgmpy.base._timeseries_base._TimeseriesCoreGraph` for the storage layout.

    Built on ``_TimeseriesCoreGraph``, restricted to directed edges via ``SUPPORTED_EDGE_TYPES``. The class holds
    fully oriented structure only: a discovery algorithm that leaves some lag-0 links unoriented produces an
    equivalence class, which is :class:`~pgmpy.base.TimeseriesPDAG`.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges ``(u, v, edge_type)`` with ``edge_type`` one of ``"->"``, ``"<-"``.

    tau_max : int, optional
        The maximum lag the graph accepts. If None, the largest lag among the stored nodes.

    exposures, outcomes, latents : set, optional
        Role assignments, passed through to the base class.

    roles : dict, optional
        A mapping of role name to variables, passed through to the base class.

    Examples
    --------
    >>> from pgmpy.base import TimeseriesDAG
    >>> G = TimeseriesDAG(
    ...     edge_list=[(("A", -1), ("A", 0), "->"), (("A", -2), ("B", 0), "->"), (("A", 0), ("B", 0), "->")]
    ... )
    >>> G.tau_max
    2
    >>> G.variables
    ['A', 'B']
    >>> sorted(G.get_edges(lag_relative=True))
    [('A', 'A', 1, '->'), ('A', 'B', 0, '->'), ('A', 'B', 2, '->')]
    >>> G.get_parents_by_lag("B")
    {0: ['A'], 2: ['A']}

    The same link written in a forward time frame reaches the same stored edge.

    >>> H = TimeseriesDAG(edge_list=[(("A", 0), ("B", 1), "->")])
    >>> H.get_edges(lag_relative=True)
    [('A', 'B', 1, '->')]
    >>> H.has_edge(("A", -1), ("B", 0))
    True

    A discovery algorithm's lagged array decodes directly.

    >>> import numpy as np
    >>> arr = np.full((2, 2, 2), "", dtype="<U3")
    >>> arr[0, 1, 1] = "-->"
    >>> TimeseriesDAG.from_adjacency(arr, variables=["A", "B"]).get_edges(lag_relative=True)
    [('A', 'B', 1, '->')]

    """

    SUPPORTED_EDGE_TYPES = frozenset(["->", "<-"])
