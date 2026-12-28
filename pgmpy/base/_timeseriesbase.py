from __future__ import annotations

import copy
import itertools
from collections.abc import Hashable, Iterable

import numpy as np

from pgmpy.base._base import _CoreGraph


class _TimeSeriesCoreGraph(_CoreGraph):
    """
    Base class for all time-series graph types in pgmpy.

    This class provides a representation of stationary time-series graphs, where the same causal structure repeats at
    every time step. Every node is a ``(variable, time)`` pair, and each link is stored once, in a lag-relative frame:
    the later endpoint at time 0 and the earlier one at ``-lag``. All specific time-series graph classes (e.g.,
    `TimeseriesDAG`, `TimeseriesPDAG`) inherit from `_TimeSeriesCoreGraph`, and are expected to define their own
    `SUPPORTED_EDGE_TYPES` to restrict the kinds of edges they can store, exactly as the static graph classes do.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        A list or iterable of edges of the form [(u, v, edge_type), ... ] to add at initialization. Each endpoint is a
        ``(variable, time)`` pair, or a bare variable name, which stands for time 0. Times may be written in any frame:
        only the lag between the two endpoints is stored.

    tau_max : int, optional (default: None)
        The maximum lag the graph accepts. If None, it is the largest lag among the stored nodes. If given, adding an
        edge with a larger lag raises a ``ValueError``.

    exposures : set, optional (default: None)
        Set of exposure variables in the graph. A ``(variable, time)`` pair marks that one node; a bare variable name
        marks every stored node of that variable.

    outcomes : set, optional (default: None)
        Set of outcome variables in the graph, given as for `exposures`.

    latents : set, optional (default: None)
        Set of latent variables in the graph, given as for `exposures`.

    roles : dict, optional (default: None)
        A dictionary mapping roles to node names, given as for `exposures`.

    Notes
    -----
    **Lag-relative storage.**

    ``(("A", 3), ("B", 5), "->")`` and ``(("A", -2), ("B", 0), "->")`` describe the same link, A causing B two steps
    later, and both are stored as ``(("A", -2), ("B", 0), "->")``. A lagged edge with an arrowhead on its earlier
    endpoint alone would make the present cause the past, and is refused.

    Examples
    --------
    >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
    >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", 3), ("B", 4), "->"), (("A", 0), ("B", 0), "->")])
    >>> sorted(G.nodes())
    [('A', -1), ('A', 0), ('B', 0)]
    >>> G.tau_max
    1
    >>> sorted(G.get_edges(lag_relative=True))
    [('A', 'B', 0, '->'), ('A', 'B', 1, '->')]
    """

    def __init__(
        self,
        edge_list: Iterable[tuple] | None = None,
        tau_max: int | None = None,
        exposures: set[Hashable] | None = None,
        outcomes: set[Hashable] | None = None,
        latents: set[Hashable] | None = None,
        roles: dict[str, str | Iterable[Hashable]] | None = None,
    ):
        # Must precede the super().__init__(): the inherited consturctor adds the edges by calling self.add_edge(),
        # which is overridden below and reads this state.
        self._set_tau_max(tau_max)
        super().__init__(
            edge_list=edge_list,
            exposures=exposures,
            outcomes=outcomes,
            latents=latents,
            roles=roles,
        )

    def _set_tau_max(self, tau_max: int | None) -> None:
        """
        Validates `tau_max` and records whether it was declared.

        Parameters
        ----------
        tau_max : int or None
            A non-negative integer, or None to have `tau_max` computed from the stored nodes.

        Raises
        ------
        TypeError
            If `tau_max` is not an integer.
        ValueError
            If `tau_max` is negative.
        """
        if tau_max is not None:
            if isinstance(tau_max, bool) or not isinstance(tau_max, (int, np.integer)):
                raise TypeError(f"tau_max must be an integer, got {type(tau_max)}")
            if tau_max < 0:
                raise ValueError(f"tau_max must be a non-negative integer, got {tau_max}")

        self._tau_max = int(tau_max) if tau_max is not None else 0
        self._tau_max_fixed = tau_max is not None

    @property
    def tau_max(self) -> int:
        """
        Returns the maximum lag of the graph.

        Returns
        -------
        int
            The declared `tau_max` or, if none was declared, the largest lag among the stored nodes.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> _TimeSeriesCoreGraph(edge_list=[(("A", -3), ("B", 0), "->")]).tau_max
        3
        >>> _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")], tau_max=4).tau_max
        4
        """
        if self._tau_max_fixed:
            return self._tau_max
        return max((-time for _, time in super().nodes()), default=0)

    def _validate_lag(self, lag: int) -> None:
        """
        Raises if `lag` exceeds a declared `tau_max`. An undeclared `tau_max` accepts any lag.

        Parameters
        ----------
        lag : int
            The lag of the edge being added.

        Raises
        ------
        ValueError
            If `tau_max` was declared and `lag` is larger.
        """
        if self._tau_max_fixed and lag > self._tau_max:
            raise ValueError(
                f"Lag {lag} exceeds the maximum lag (tau_max) of {self._tau_max}. "
                "Please set tau_max to a higher value if you want to allow this lag."
            )

    @staticmethod
    def _normalize_node(node) -> tuple:
        """
        Converts a node to a ``(variable, time)`` pair.

        Parameters
        ----------
        node : Hashable, tuple, or object with ``to_tuple``
            A ``(variable, time)`` pair, a ``DynamicNode``, or a bare variable name, which becomes ``(name, 0)``.

        Returns
        -------
        tuple
            The ``(variable, time)`` pair.

        Raises
        ------
        ValueError
            If a tuple or list does not have exactly two elements.
        TypeError
            If the time is not an integer, or the variable is None or unhashable.
        """

        if hasattr(node, "to_tuple"):
            node = node.to_tuple()
        if isinstance(node, (tuple, list)):
            if len(node) != 2:
                raise ValueError(f"Node must be (variable, time) pair. Got : {tuple(node)}")
            var, offset = node
            if isinstance(offset, bool) or not isinstance(offset, (int, np.integer)):
                raise TypeError(f"The time of node {(var, offset)} must be an integer, got {type(offset)}")
            if var is None or not isinstance(var, Hashable):
                raise TypeError(f"Variable names must be hashable and not None. Got {var} of type {type(var)}")
            return var, int(offset)
        if node is None:
            raise TypeError("Variable names must be hashable and not None. Got None")
        return (node, 0)

    def _normalize_edge(self, u, v, edge_type: str | None) -> tuple:
        """
        Converts an edge to its stored form ``((u_variable, -lag), (v_variable, 0), edge_type)``.

        The endpoints may be written in any time frame and in either order. An edge written from the later endpoint to
        the earlier one is turned round, and its edge type is flipped to match.

        Parameters
        ----------
        u, v : Hashable or tuple
            The endpoints, as accepted by `_normalize_node`.

        edge_type : str or None
            The edge type as written from `u` to `v`, or None to match any edge type.

        Returns
        -------
        tuple
            ``(earlier_node, later_node, edge_type)``, with the later node at time 0.
        """

        u, v = self._normalize_node(u), self._normalize_node(v)
        lag = v[1] - u[1]
        if lag < 0:
            if edge_type is not None:
                markers = self._to_markers((u, v, edge_type))
                edge_type = self._to_edge_type(v, u, markers)
            u, v = v, u
            lag = -lag
        return ((u[0], -lag), (v[0], 0), edge_type)

    def _to_nodes(self, nodes) -> list:
        """
        Resolves a node argument to the stored nodes it names.

        A ``(variable, time)`` tuple is that node, and a bare variable name is every stored node of that variable. A
        list is always a collection, never a node, so that ``[2, 0]`` means the variables 2 and 0 when variable names
        are integers, as they are by default from `from_adjacency`.

        Parameters
        ----------
        nodes : Hashable, tuple, or iterable of those
            One node or variable name, or several.

        Returns
        -------
        list
            The ``(variable, time)`` nodes named.

        Raises
        ------
        ValueError
            If a bare variable name matches no node in the graph.
        """

        def is_node(target) -> bool:
            return hasattr(target, "to_tuple") or (
                isinstance(target, tuple)
                and len(target) == 2
                and isinstance(target[1], (int, np.integer))
                and not isinstance(target[1], bool)
            )

        if isinstance(nodes, str) or is_node(nodes) or not hasattr(nodes, "__iter__"):
            nodes = [nodes]
        resolved = []
        for target in nodes:
            node = self._normalize_node(target)
            if is_node(target):
                resolved.append(node)
                continue
            stored = [other for other in self.nodes() if other[0] == node[0]]
            if not stored:
                raise ValueError(f"Variable '{node[0]}' not found in the graph.")
            resolved.extend(stored)
        return resolved

    def add_node(self, node: Hashable, /, **attr) -> None:
        """
        Add a node to the graph.

        A node added on its own is placed at time 0, whatever time is written, unless that exact node is already in the
        graph. Nodes at other times are created by `add_edge`, as the earlier endpoint of a lagged edge.

        Parameters
        ----------
        node : Hashable or tuple
            A ``(variable, time)`` pair or a bare variable name.

        attr : keyword arguments, optional
            Attributes to set or update, as in the parent class.

        Returns
        -------
        None

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph()
        >>> G.add_node(("A", -3))
        >>> list(G.nodes())
        [('A', 0)]
        """
        node = self._normalize_node(node)
        if not super().has_node(node):
            node = (node[0], 0)
        super().add_nodes_from([(node, attr)])

    def add_nodes_from(self, nodes: Iterable[Hashable], **attr) -> None:
        """
        Add multiple nodes to the graph, each as in `add_node`.

        Parameters
        ----------
        nodes : iterable
            ``(variable, time)`` pairs or bare variable names. An item may also be a ``(node, attributes)`` pair, whose
            attributes override the shared ones for that node.

        attr : keyword arguments, optional
            Shared attributes to set or update.

        Returns
        -------
        None

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph()
        >>> G.add_nodes_from(["A", ("B", 2)])
        >>> sorted(G.nodes())
        [('A', 0), ('B', 0)]
        """
        for node in nodes:
            if isinstance(node, tuple) and len(node) == 2 and isinstance(node[1], dict):
                self.add_node(node[0], **(attr | node[1]))
            else:
                self.add_node(node, **attr)

    def add_edge(self, u: Hashable, v: Hashable, edge_type: str) -> None:
        """
        Add an edge between u and v.

        The endpoints may be written in any time frame: only the lag between them is stored, with the later endpoint at
        time 0. The nodes are added automatically if they are not already in the graph.

        Parameters
        ----------
        u, v : Hashable or tuple
            ``(variable, time)`` pairs, or bare variable names, which stand for time 0.

        edge_type : str
            Must be one of the values in `SUPPORTED_EDGE_TYPES`. This argument is required.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If `edge_type` is not in `SUPPORTED_EDGE_TYPES`, if the lag exceeds a declared `tau_max`, if a lagged edge
            is undirected (``"--"``) or puts an arrowhead on its earlier endpoint alone, or if the parent class refuses
            the edge, for example because it already exists.

        See Also
        --------
        remove_edge : Remove an edge, written in any time frame.
        get_lag : The lag of an edge.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph()
        >>> G.add_edge(("A", 3), ("B", 5), "->")
        >>> G.get_edges()
        [(('A', -2), ('B', 0), '->')]
        """
        if not isinstance(edge_type, str) or edge_type not in self.SUPPORTED_EDGE_TYPES:
            raise ValueError(f"edge_type must be one of {self.SUPPORTED_EDGE_TYPES}. Got {(u, v, edge_type)}.")
        u, v, edge_type = self._normalize_edge(u, v, edge_type)
        self._validate_lag(-u[1])
        if u[1] != 0:
            if edge_type == "--":
                raise ValueError(
                    f"The edge {u} -- {v} is undirected, but a lagged link is oriented by time. Use '->' from the "
                    f"earlier endpoint."
                )
            markers = self._to_markers((u, v, edge_type))
            if markers[u] == ">" and markers[v] != ">":
                raise ValueError(
                    f"The edge {u} {edge_type} {v} points backwards in time. A lagged link must not put an "
                    f"arrowhead on the earlier endpoint alone."
                )
        super().add_edge(u, v, edge_type=edge_type)

    def remove_edge(self, u: Hashable, v: Hashable, edge_type: str) -> None:
        """
        Remove an edge between u and v.

        Parameters
        ----------
        u, v : Hashable or tuple
            The endpoints, in any time frame, as in `add_edge`.

        edge_type : str
            The edge type as written from `u` to `v`. This argument is required.

        Returns
        -------
        None

        See Also
        --------
        add_edge : Add an edge, written in any time frame.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -2), ("B", 0), "->")])
        >>> G.remove_edge(("A", 5), ("B", 7), "->")
        >>> G.get_edges()
        []
        """
        u, v, edge_type = self._normalize_edge(u, v, edge_type)
        super().remove_edge(u, v, edge_type=edge_type)

    def has_edge(self, u: Hashable, v: Hashable, edge_type: str | None = None) -> bool:
        """
        Returns True if the graph has an edge between nodes u and v.

        Parameters
        ----------
        u, v : Hashable or tuple
            The endpoints, in any time frame, as in `add_edge`.

        edge_type : str, optional (default: None)
            The edge type as written from `u` to `v`. If None, an edge of any type counts.

        Returns
        -------
        bool

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")])
        >>> G.has_edge(("A", 4), ("B", 5))
        True
        >>> G.has_edge(("A", -1), ("B", 0), "->")
        True
        >>> G.has_edge(("B", 0), ("A", -1), "->")
        False
        """
        u, v, edge_type = self._normalize_edge(u, v, edge_type)
        return super().has_edge(u, v, edge_type)

    def get_edge_type(self, u: Hashable, v: Hashable) -> set[str]:
        """
        Returns the set of edge types connecting `u` and `v`, each read from `u`'s endpoint.

        The endpoints may be written in any time frame, as in `has_edge`, and the types keep the order the endpoints
        are given in.

        Parameters
        ----------
        u, v : Hashable or tuple
            ``(variable, time)`` pairs, or bare variable names, which stand for time 0.

        Returns
        -------
        set of str
            The edge type(s) between `u` and `v`, each oriented from `u` to `v`.

        Raises
        ------
        ValueError
            If there is no edge between `u` and `v`.

        See Also
        --------
        has_edge : Whether a (typed) edge exists between two nodes.
        get_marker : The endpoint marker at one end of an edge.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")])
        >>> G.get_edge_type(("A", 4), ("B", 5))
        {'->'}
        >>> G.get_edge_type(("B", 5), ("A", 4))
        {'<-'}
        """
        u, v = self._normalize_node(u), self._normalize_node(v)
        shift = max(u[1], v[1])
        return super().get_edge_type((u[0], u[1] - shift), (v[0], v[1] - shift))

    def get_marker(self, u: Hashable, v: Hashable) -> str:
        """
        Returns the endpoint marker at `v` on the edge between `u` and `v`.

        The endpoints may be written in any time frame, as in `has_edge`.

        Parameters
        ----------
        u, v : Hashable or tuple
            ``(variable, time)`` pairs, or bare variable names, which stand for time 0. The marker at `v` is returned.

        Returns
        -------
        str
            One of ``"-"`` (tail), ``">"`` (arrowhead), or ``"o"`` (circle).

        Raises
        ------
        ValueError
            If there is no edge between `u` and `v`, or the pair is joined by parallel edges.

        See Also
        --------
        get_edge_type : The full edge type(s) between two nodes.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")])
        >>> G.get_marker(("A", 4), ("B", 5))
        '>'
        >>> G.get_marker(("B", 5), ("A", 4))
        '-'
        """
        u, v = self._normalize_node(u), self._normalize_node(v)
        shift = max(u[1], v[1])
        return super().get_marker((u[0], u[1] - shift), (v[0], v[1] - shift))

    def with_role(self, role: str, variables, inplace: bool = False):
        """
        Return a new graph with the specified role assigned to nodes or to whole variables.

        A ``(variable, time)`` pair marks that one node; a bare variable name marks every node the variable has when the
        role is assigned. A node added afterwards does not get the role.

        Parameters
        ----------
        role : str
            The name of the role to assign, e.g., "exposures", "outcomes", "latents".

        variables : Hashable, tuple, or iterable of those
            Nodes, bare variable names, or a mixture.

        inplace : bool, optional (default: False)
            If True, modifies the current graph in place and returns None.

        Returns
        -------
        graph of same type as self, or None
            A new instance with the role assigned, or None if `inplace` is True.

        Raises
        ------
        ValueError
            If a bare variable name matches no node in the graph.

        See Also
        --------
        without_role : Remove a role, given in the same way.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("A", 0), "->")])
        >>> sorted(G.with_role(role="latents", variables="A").latents)
        [('A', -1), ('A', 0)]
        >>> sorted(G.with_role(role="latents", variables=[("A", -1)]).latents)
        [('A', -1)]
        """
        return super().with_role(role=role, variables=self._to_nodes(variables), inplace=inplace)

    def without_role(self, role: str, variables=None, inplace: bool = False):
        """
        Return a new graph with the specified role removed from nodes or from whole variables.

        Parameters
        ----------
        role : str
            The name of the role to remove, e.g., "exposures", "outcomes", "latents".

        variables : Hashable, tuple, or iterable of those, optional (default: all nodes with the role)
            Nodes or bare variable names, as in `with_role`. If None, the role is removed from every node.

        inplace : bool, optional (default: False)
            If True, modifies the current graph in place and returns None.

        Returns
        -------
        graph of same type as self, or None
            A new instance with the role removed, or None if `inplace` is True.

        See Also
        --------
        with_role : Assign a role, given in the same way.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("A", 0), "->")], latents={"A"})
        >>> sorted(G.without_role(role="latents", variables=[("A", 0)]).latents)
        [('A', -1)]
        """
        if variables is None:
            return super().without_role(role=role, variables=None, inplace=inplace)
        return super().without_role(role=role, variables=self._to_nodes(variables), inplace=inplace)

    @property
    def variables(self) -> list:
        """
        Returns the variable names in the graph, each once, whatever times it is stored at.

        The order also fixes the row and column order of the array `to_adjacency` returns.

        Returns
        -------
        list
            The variable names: integer names first, in numeric order, so the names `from_adjacency` gives by default
            come back as ``0, 1, ..., N - 1``; then every other name, sorted by its string form.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> _TimeSeriesCoreGraph(edge_list=[(("B", -2), ("A", 0), "->"), (("B", -1), ("A", 0), "->")]).variables
        ['A', 'B']
        """
        return sorted(
            {var for var, _ in super().nodes()},
            key=lambda var: (0, var) if isinstance(var, (int, np.integer)) else (1, str(var)),
        )

    def get_parents(self, nodes: Hashable) -> set:
        """
        Returns the parents of a node, or the union of parents over an iterable of nodes.

        Only stored parents are returned. Parents are stored only for nodes at time 0, so a lagged node such as
        ``(variable, -1)`` has no stored parents, though stationarity implies it has the same parents as
        ``(variable, 0)``, one step earlier. To get them, ask at time 0, or use `get_parents_by_lag`. A bare variable
        name therefore gives the parents of its time-0 node.

        Parameters
        ----------
        nodes : Hashable, tuple, or iterable of those
            A ``(variable, time)`` pair, a bare variable name, or a list/set of them. A bare name stands for every
            stored node of that variable.

        Returns
        -------
        nodes : set
            Set of parent nodes, as ``(variable, time)`` pairs.

        Raises
        ------
        ValueError
            If a node is not in the graph, or a bare variable name matches no node.

        See Also
        --------
        get_children : Child nodes.
        get_parents_by_lag : The parents of a variable, grouped by lag.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->"), (("C", 0), ("B", 0), "->")])
        >>> sorted(G.get_parents(("B", 0)))
        [('A', -1), ('C', 0)]
        >>> sorted(G.get_parents(("A", -1)))
        []
        """
        return super().get_parents(self._to_nodes(nodes))

    def get_children(self, nodes: Hashable) -> set:
        """
        Returns the children of a node, or the union of children over an iterable of nodes.

        Only stored children are returned. The children of a node at time 0 are its same-time children; its effects at
        later times are implied by stationarity, and appear as the children of its lagged nodes. A bare variable name
        returns both.

        Parameters
        ----------
        nodes : Hashable, tuple, or iterable of those
            A ``(variable, time)`` pair, a bare variable name, or a list/set of them. A bare name stands for every
            stored node of that variable.

        Returns
        -------
        nodes : set
            Set of child nodes, as ``(variable, time)`` pairs.

        Raises
        ------
        ValueError
            If a node is not in the graph, or a bare variable name matches no node.

        See Also
        --------
        get_parents : Parent nodes.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->"), (("A", 0), ("C", 0), "->")])
        >>> sorted(G.get_children(("A", 0)))
        [('C', 0)]
        >>> sorted(G.get_children("A"))
        [('B', 0), ('C', 0)]
        """
        return super().get_children(self._to_nodes(nodes))

    def get_edges(
        self,
        data: bool = True,
        edge_types: Iterable[str] | None = None,
        lag: int | Iterable[int] | None = None,
        lag_relative: bool = False,
    ) -> list[tuple]:
        """
        Retrieve the edges of the graph, optionally filtered by edge type and lag.

        Parameters
        ----------
        data : bool, optional (default: True)
            If True, the edge type is included in each tuple.

        edge_types : iterable of str, optional (default: all)
            If given, only edges of these types are returned.

        lag : int or iterable of int, optional (default: all)
            If given, only edges at these lags are returned: ``lag=0`` gives the contemporaneous edges, and
            ``lag=range(1, G.tau_max + 1)`` the lagged ones.

        lag_relative : bool, optional (default: False)
            If False, each edge is ``(u, v, edge_type)`` with ``(variable, time)`` nodes, as stored. If True, each edge
            is ``(u_variable, v_variable, lag, edge_type)``, the form in which tigramite reports links.

        Returns
        -------
        list
            A list of edge tuples, in the form chosen by `data` and `lag_relative`.

        See Also
        --------
        get_lag : The lag of one edge.
        to_adjacency : The edges as a tigramite array.

        Notes
        -----
        The earlier endpoint comes first, except that with ``lag_relative=False`` an edge whose earlier-first type is
        ``"-o"`` is given as ``_CoreGraph.get_edges`` gives it, later endpoint first with the canonical type ``"o-"``,
        so that inherited methods only ever see canonical edge types.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->"), (("A", 0), ("B", 0), "->")])
        >>> sorted(G.get_edges())
        [(('A', -1), ('B', 0), '->'), (('A', 0), ('B', 0), '->')]
        >>> G.get_edges(lag=1, lag_relative=True)
        [('A', 'B', 1, '->')]
        """
        if lag is None:
            lags = None
        elif isinstance(lag, (int, np.integer)) and not isinstance(lag, bool):
            lags = {int(lag)}
        else:
            lags = {int(value) for value in lag}
        edges = []
        for u, v, edge_type in super().get_edges(data=True, edge_types=edge_types):
            earlier, later, lag_type = u, v, edge_type
            if u[1] > v[1]:
                markers = self._to_markers((u, v, edge_type))
                earlier, later, lag_type = v, u, self._to_edge_type(v, u, markers)
            edge_lag = -earlier[1]
            if lags is not None and edge_lag not in lags:
                continue
            if lag_relative:
                edges.append((earlier[0], later[0], edge_lag, lag_type) if data else (earlier[0], later[0], edge_lag))
            elif lag_type == "-o":
                edges.append((u, v, edge_type) if data else (u, v))
            else:
                edges.append((earlier, later, lag_type) if data else (earlier, later))
        return edges

    def get_lag(self, u: Hashable, v: Hashable) -> int:
        """
        Returns the lag of the edge between u and v.

        Parameters
        ----------
        u, v : Hashable or tuple
            The endpoints, in any time frame and in either order.

        Returns
        -------
        int
            The number of time steps between the two endpoints.

        Raises
        ------
        ValueError
            If the graph has no edge between `u` and `v` at that lag.

        See Also
        --------
        get_edges : All edges, with their lags if ``lag_relative=True``.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -2), ("B", 0), "->")])
        >>> G.get_lag(("A", 5), ("B", 7))
        2
        """
        u_stored, v_stored, _ = self._normalize_edge(u, v, None)
        if not super().has_edge(u_stored, v_stored):
            raise ValueError(f"No such edge: {u} -- {v}")
        return -u_stored[1]

    def get_parents_by_lag(self, variable: Hashable) -> dict[int, list]:
        """
        Returns the parents of a variable, grouped by lag.

        For each lag, this lists the variables at that distance in the past that are parents of `variable` at time 0.

        Parameters
        ----------
        variable : Hashable
            A variable name. A ``(variable, time)`` pair is also accepted, and only its variable is used.

        Returns
        -------
        dict
            A mapping from lag to the sorted list of parent variables at that lag. A variable stored only as a lagged
            parent has no parents, and gives ``{}``.

        Raises
        ------
        ValueError
            If the variable is not in the graph.

        See Also
        --------
        get_parents : The parents as ``(variable, time)`` nodes.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> edges = [(("A", -1), ("A", 0), "->"), (("A", -2), ("B", 0), "->"), (("A", 0), ("B", 0), "->")]
        >>> G = _TimeSeriesCoreGraph(edge_list=edges)
        >>> G.get_parents_by_lag("B")
        {0: ['A'], 2: ['A']}
        >>> G.get_parents_by_lag("A")
        {1: ['A']}
        """
        variable = self._normalize_node(variable)[0]
        if variable not in self.variables:
            raise ValueError(f"Variable not in the graph: {variable}.")
        if not super().has_node((variable, 0)):
            return {}
        parents: dict[int, list] = {}
        for parent in _CoreGraph.get_parents(self, (variable, 0)):
            parents.setdefault(-parent[1], []).append(parent[0])
        return {lag: sorted(variables, key=str) for lag, variables in sorted(parents.items())}

    @classmethod
    def from_adjacency(cls, adj, encoding: str = "tigramite", variables: Iterable[Hashable] | None = None):
        """
        Create a graph from a tigramite adjacency array of shape ``(N, N, tau_max + 1)``.

        ``adj[i, j, tau]`` describes the link from variable `i` at time ``-tau`` to variable `j` at time 0. The array
        may hold tigramite's string marks (``"-->"``, ``"o-o"``, ``"<->"``, ...), as returned by PCMCI and PCMCI+, or
        0/1 values that mark only where a link is. A lag-0 link is written in both ``adj[i, j, 0]`` and ``adj[j, i,
        0]``, each as seen from its own row.

        Parameters
        ----------
        adj : array-like
            A three-dimensional array of shape ``(N, N, tau_max + 1)``, of string marks or of 0/1 values.

        encoding : str, optional (default: "tigramite")
            Only ``"tigramite"`` is supported. The two-dimensional encodings of the static graph classes have no axis
            for the lag.

        variables : iterable of Hashable, optional (default: None)
            Names for the N variables, in array order. If None, the variables are named ``0`` to ``N - 1``.

        Returns
        -------
        graph object
            A new graph of the calling class, with `tau_max` declared as ``adj.shape[2] - 1``.

        Raises
        ------
        ValueError
            If `encoding` is not ``"tigramite"``, if the array has the wrong shape, if `variables` does not name every
            variable exactly once, if a mark is unknown or not one the class can hold, if the two cells of a lag-0 link
            disagree, or if a numeric cell is not 0 or 1.

        See Also
        --------
        to_adjacency : The encoding counterpart.

        Examples
        --------
        >>> import numpy as np
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> adj = np.full((2, 2, 2), "", dtype="<U3")
        >>> adj[0, 1, 1] = "-->"
        >>> G = _TimeSeriesCoreGraph.from_adjacency(adj, variables=["A", "B"])
        >>> G.get_edges(lag_relative=True)
        [('A', 'B', 1, '->')]
        >>> G.tau_max
        1
        """
        if encoding != "tigramite":
            raise ValueError(
                f"{cls.__name__} only supports encoding='tigramite'; got encoding={encoding!r}. The "
                f"two-dimensional encodings have no axis for the lag."
            )
        mark_to_edge_type = {
            "-->": "->",
            "<--": "<-",
            "o-o": "--",
            "<->": "<>",
            "o->": "o>",
            "<-o": "<o",
        }
        adj = np.asarray(adj)
        if adj.dtype.kind == "S":
            adj = adj.astype(str)
        if adj.ndim != 3 or adj.shape[0] != adj.shape[1] or adj.shape[2] == 0:
            raise ValueError(
                f"Expected a three-dimensional array of shape (N, N, tau_max + 1), the third axis being "
                f"the lag. Got shape {adj.shape}."
            )
        n_vars, _, n_lags = adj.shape
        if variables is None:
            variables = list(range(n_vars))
        else:
            variables = list(variables)
            if len(variables) != n_vars:
                raise ValueError(f"Got {len(variables)} names for {n_vars} variables.")
            if len(set(variables)) != n_vars:
                raise ValueError(f"Variable names must be unique. Got: {variables}")

        is_string = adj.dtype.kind in "US"
        if adj.dtype.kind == "O":
            kinds = {isinstance(cell, str) for cell in adj.flat}
            if kinds == {True, False}:
                raise ValueError("adj mixes string marks and numbers. Use tigramite marks or 0/1, not both.")
            is_string = kinds == {True}
        if is_string:
            mirror = str.maketrans("<>", "><")
            for i, j in itertools.combinations(range(n_vars), 2):
                upper, lower = str(adj[i, j, 0]), str(adj[j, i, 0])
                if upper[::-1].translate(mirror) != lower:
                    raise ValueError(
                        f"adj[{i}, {j}, 0] = '{upper}' and adj[{j}, {i}, 0] = '{lower}' do not describe the same "
                        f"link. A lag-0 link is written in both cells, the second the mirror of the first."
                    )
        edge_list = []
        for i, j, tau in itertools.product(range(n_vars), range(n_vars), range(n_lags)):
            cell = adj[i, j, tau]
            if is_string:
                mark = str(cell)
                if mark == "":
                    continue
                if tau == 0 and i > j:
                    continue
                edge_type = mark_to_edge_type.get(mark)
                if edge_type is None or edge_type not in cls.SUPPORTED_EDGE_TYPES:
                    raise ValueError(
                        f"adj[{i}, {j}, {tau}] = '{mark}' is not a link {cls.__name__} can hold. Supported "
                        f"edge types are {sorted(cls.SUPPORTED_EDGE_TYPES)}."
                    )
                edge_list.append(((variables[i], -tau), (variables[j], 0), edge_type))
            else:
                if cell == 0:
                    continue
                if cell != 1:
                    raise ValueError(f"adj[{i}, {j}, {tau}] = {cell} is not a 0/1 link marker.")
                symmetric = tau == 0 and adj[j, i, 0] == 1
                edge_type = "--" if symmetric else "->"
                if edge_type not in cls.SUPPORTED_EDGE_TYPES:
                    raise ValueError(
                        f"adj[{i}, {j}, 0] and adj[{j}, {i}, 0] are both 1, which marks an unoriented link. "
                        f"{cls.__name__} supports {sorted(cls.SUPPORTED_EDGE_TYPES)}."
                    )
                if symmetric and i > j:
                    continue
                edge_list.append(((variables[i], -tau), (variables[j], 0), edge_type))

        model = cls(edge_list=edge_list, tau_max=n_lags - 1)
        present = set(model.variables)
        model.add_nodes_from([(variable, 0) for variable in variables if variable not in present])
        return model

    def to_adjacency(
        self,
        encoding: str = "tigramite",
        variables: Iterable[Hashable] | None = None,
    ):
        """
        Return the graph as a tigramite adjacency array of shape ``(N, N, tau_max + 1)``.

        ``out[i, j, tau]`` holds the tigramite mark of the link from variable `i` at time ``-tau`` to variable `j` at
        time 0, or ``""`` for no link. A lag-0 link is written in both cells, each as seen from its own row.

        Parameters
        ----------
        encoding : str, optional (default: "tigramite")
            Only ``"tigramite"`` is supported.

        variables : iterable of Hashable, optional (default: None)
            The order of the first two axes. If None, the order of `variables` is used.

        Returns
        -------
        numpy.ndarray
            An array of tigramite string marks.

        Raises
        ------
        ValueError
            If `encoding` is not ``"tigramite"``, if `variables` leaves out a variable of the graph or names one twice,
            or if an edge type has no tigramite mark.

        See Also
        --------
        from_adjacency : The decoding counterpart.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->"), (("A", 0), ("B", 0), "->")])
        >>> adj = G.to_adjacency()
        >>> adj.shape
        (2, 2, 2)
        >>> adj[:, :, 0].tolist()
        [['', '-->'], ['<--', '']]
        >>> adj[:, :, 1].tolist()
        [['', '-->'], ['', '']]
        """
        if encoding != "tigramite":
            raise ValueError(
                f"{type(self).__name__} only supports encoding='tigramite'; got encoding={encoding!r}. The "
                f"two-dimensional encodings have no axis for the lag."
            )

        to_mark = {
            "->": "-->",
            "<-": "<--",
            "--": "o-o",
            "<>": "<->",
            "o>": "o->",
            "<o": "<-o",
        }

        variables = list(self.variables) if variables is None else list(variables)
        if len(set(variables)) != len(variables):
            raise ValueError(f"Variable names must be unique. Got: {variables}")
        if missing := (set(self.variables) - set(variables)):
            raise ValueError(f"Variables missing from the requested order: {sorted(missing, key=str)}")
        index = {var: i for i, var in enumerate(variables)}
        out = np.full((len(variables), len(variables), self.tau_max + 1), "", dtype="<U3")
        for u, v, tau, edge_type in self.get_edges(lag_relative=True):
            if edge_type not in to_mark:
                raise ValueError(f"No tigramite mark for the edge type '{edge_type}'.")
            if out[index[u], index[v], tau]:
                raise ValueError(
                    f"{u} and {v} have more than one link at lag {tau}. A tigramite array holds one mark per "
                    f"variable pair and lag."
                )
            out[index[u], index[v], tau] = to_mark[edge_type]
            if tau == 0:
                markers = self._to_markers(((u, 0), (v, 0), edge_type))
                out[index[v], index[u], 0] = to_mark[self._to_edge_type((v, 0), (u, 0), markers)]
        return out

    def get_subgraph(self, nodes: Iterable[Hashable] | None = None, edge_types: Iterable[str] | None = None):
        """
        Returns a subgraph as an independent copy of the same class, filtered by nodes and/or edge types.

        The returned graph keeps the requested nodes at their stored times with a deep copy of their attributes, roles
        included, every edge between them of the requested edge types, and a declared `tau_max`.

        Parameters
        ----------
        nodes : iterable, optional (default: all nodes)
            ``(variable, time)`` pairs or bare variable names. A bare name keeps every stored node of that variable.

        edge_types : iterable of str, optional (default: all edge types)
            The edge types to keep.

        Returns
        -------
        subgraph : graph object
            A new graph of the same class as `self`, restricted to the selected nodes and edge types.

        Raises
        ------
        ValueError
            If a node is not in the graph, or a bare variable name matches no node.

        See Also
        --------
        copy : Copy of the whole graph, made with this method.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G = _TimeSeriesCoreGraph(edge_list=[(("A", -2), ("B", 0), "->"), (("B", 0), ("C", 0), "->")])
        >>> sorted(G.get_subgraph(["A", "B"]).get_edges(lag_relative=True))
        [('A', 'B', 2, '->')]
        """
        nodes = set(super().nodes()) if nodes is None else set(self._to_nodes(nodes))
        if missing := (nodes - set(super().nodes())):
            raise ValueError(f"Nodes {sorted(missing, key=str)} not in graph.")

        subgraph = self.__class__()
        subgraph._set_tau_max(self.tau_max if self._tau_max_fixed else None)
        _CoreGraph.add_nodes_from(
            subgraph, [(node, copy.deepcopy(attr)) for node, attr in super().nodes(data=True) if node in nodes]
        )
        for u, v, edge_type in super().get_edges(data=True, edge_types=edge_types):
            if u in nodes and v in nodes:
                subgraph.add_edge(u, v, edge_type=edge_type)
        return subgraph

    def __eq__(self, other) -> bool:
        """
        Checks if two graphs are equal. Two graphs are considered equal if the parent class finds them equal (same
        nodes, edges, exposures, outcomes, latent variables, and variable roles) and they have the same `tau_max`.

        Parameters
        ----------
        other : graph object
            The other graph to compare with.

        Returns
        -------
        bool :
            True if the graphs are equal, False otherwise.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G1 = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")])
        >>> G2 = _TimeSeriesCoreGraph(edge_list=[(("A", 4), ("B", 5), "->")])
        >>> G3 = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")], tau_max=3)
        >>> G1 == G2
        True
        >>> G1 == G3
        False
        """
        return super().__eq__(other) and self.tau_max == other.tau_max

    def __hash__(self) -> int:
        """
        Returns a hash derived from the same things ``__eq__`` compares: the parent class's hash and `tau_max`. Equal
        graphs therefore hash equally.

        Returns
        -------
        int
            The hash value of the graph.

        Examples
        --------
        >>> from pgmpy.base._timeseriesbase import _TimeSeriesCoreGraph
        >>> G1 = _TimeSeriesCoreGraph(edge_list=[(("A", -1), ("B", 0), "->")])
        >>> G2 = _TimeSeriesCoreGraph(edge_list=[(("B", 0), ("A", -1), "<-")])
        >>> hash(G1) == hash(G2)
        True
        """
        return hash((super().__hash__(), self.tau_max))
