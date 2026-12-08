from itertools import combinations
from typing import TYPE_CHECKING

from pgmpy.base._base import _CoreGraph

if TYPE_CHECKING:
    from pgmpy.base import DAG


class MAG(_CoreGraph):
    """
    Class for representing Maximal Ancestral Graphs (MAGs).

    A MAG has directed (``"->"``), bidirected (``"<>"``) and undirected (``"--"``) edges: bidirected edges encode
    latent confounding and undirected edges encode selection bias. It is *maximal*: no edge can be added without
    changing the implied conditional independencies. Every vertex is observed, so the ``latents`` role cannot be
    assigned.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges of the form ``(u, v, edge_type)`` with ``edge_type`` one of ``"->"``, ``"<-"``, ``"<>"``, ``"--"``.

    exposures, outcomes : set, default=set()
        Treatment / response variables (causal-analysis roles).

    roles : dict, optional (default: None)
        A mapping of role name to node(s); equivalent to calling ``with_role`` for each entry.

    Examples
    --------
    >>> from pgmpy.base import MAG
    >>> mag = MAG(edge_list=[("L", "A", "->"), ("A", "B", "<>")])
    >>> sorted(mag.get_edges(data=True))
    [('A', 'B', '<>'), ('L', 'A', '->')]

    References
    ----------
    - :footcite:t:`zhang_2008`
    """

    SUPPORTED_EDGE_TYPES = frozenset(["->", "<-", "<>", "--"])
    SUPPORTS_LATENTS = False

    def is_maximal(self) -> bool:
        """
        Check whether the graph is maximal.

        An ancestral graph is maximal when no edge can be added without changing the implied
        conditional-independence relations -- equivalently, when every pair of non-adjacent nodes
        can be m-separated by some subset of the remaining nodes. By the characterization of
        :footcite:t:`zhang_2008` this holds exactly when no *primitive* inducing path (an inducing
        path relative to the full vertex set: every intermediate node is a collider and an
        ancestor of an endpoint) joins a non-adjacent pair.

        Returns
        -------
        bool
            True if the graph is maximal, False otherwise.

        See Also
        --------
        has_inducing_path : The underlying inducing-path query.
        is_mseparated : The m-separation query maximality is defined through.

        Examples
        --------
        >>> from pgmpy.base import MAG
        >>> edges = [("A", "B", "<>"), ("A", "C", "<>"), ("B", "D", "<>"), ("A", "D", "->"), ("B", "C", "->")]
        >>> MAG(edge_list=edges).is_maximal()  # C ... D joined by an inducing path
        False
        >>> MAG(edge_list=[*edges, ("C", "D", "<>")]).is_maximal()
        True

        """
        nodes = set(self.nodes())
        return not any(
            not self.has_edge(u, v) and self.has_inducing_path(u, v, w=nodes) for u, v in combinations(self.nodes(), 2)
        )

    def is_visible_edge(self, u, v):
        """
        Whether the directed edge ``u -> v`` is visible in the MAG.

        A directed edge ``u -> v`` is visible if there is a node ``c`` not adjacent to ``v`` such
        that either ``c *-> u``, or there is a collider path from ``c`` into ``u`` on which every
        intermediate node is a parent of ``v``.

        Parameters
        ----------
        u, v : Hashable
            The tail and head of the directed edge.

        Returns
        -------
        bool

        Examples
        --------
        >>> from pgmpy.base import MAG
        >>> mag = MAG(edge_list=[("A", "D", "->"), ("B", "C", "->"), ("X", "A", "->")])
        >>> mag.is_visible_edge("A", "D")
        True
        >>> mag.is_visible_edge("B", "C")
        False
        """
        if v not in self.get_children(u):
            return False

        parents_v = self.get_parents(v)
        neighbors_v = self.get_neighbors(v)

        # Step 1: Collect u and the parents of v that a bidirected path through parents of v joins to u. These are
        #         the possible last nodes before u on a collider path into u.
        collider_nodes = {u}
        frontier = [u]
        while frontier:
            node = frontier.pop()
            for spouse in self.get_spouses(node):
                if spouse in parents_v and spouse not in collider_nodes:
                    collider_nodes.add(spouse)
                    frontier.append(spouse)

        # Step 2: The edge is visible if a node not adjacent to v has an edge into one of them.
        for node in collider_nodes:
            for c in self.get_neighbors(node, {"<-", "<>"}):
                if c not in neighbors_v:
                    return True
        return False

    def to_dag(self, latent_prefix: str = "U") -> "DAG":
        """
        Returns the canonical DAG of the MAG, with an explicit latent variable for each bidirected edge.

        It is the canonical DAG of the MAG read as an ADMG (:meth:`pgmpy.base.ADMG.to_dag`), and keeps the roles.

        Parameters
        ----------
        latent_prefix : str (default: "U")
            Prefix of the names of the new latent nodes.

        Raises
        ------
        NotImplementedError
            If the MAG has undirected (selection) edges.

        Examples
        --------
        >>> from pgmpy.base import MAG
        >>> mag = MAG(edge_list=[("V", "X", "<>"), ("X", "Y", "->")])
        >>> sorted(mag.to_dag().edges())
        [('U_V_X', 'V'), ('U_V_X', 'X'), ('X', 'Y')]
        """
        from pgmpy.base import ADMG

        if self.get_edges(data=False, edge_types={"--"}):
            raise NotImplementedError("to_dag is not implemented for MAGs with undirected (selection) edges.")

        admg = ADMG(edge_list=self.get_edges(data=True))
        admg.add_nodes_from(self.nodes())
        for role, variables in self.get_role_dict().items():
            admg.with_role(role=role, variables=variables, inplace=True)
        return admg.to_dag(latent_prefix=latent_prefix)

    def lower_manipulation(self, X, inplace=False):
        """
        Return the MAG after lower manipulation of `X`.

        Visible directed edges out of `X` are removed; invisible ones are removed and replaced by a
        bidirected edge from the child to each of its other (non-`X`) neighbours, to preserve the
        conditional independencies.

        Parameters
        ----------
        X : set
            The nodes to manipulate.

        inplace : bool (default: False)
            If True, modify and return this graph; otherwise return a modified copy.

        Returns
        -------
        MAG

        Examples
        --------
        >>> from pgmpy.base import MAG
        >>> mag = MAG(edge_list=[("A", "B", "->"), ("C", "B", "->")])
        >>> new_mag = mag.lower_manipulation({"A"})
        >>> new_mag.has_edge("B", "C", "<>")
        True
        """
        new_mag = self if inplace else self.copy()

        visible, invisible = [], []
        for u in X:
            for v in self.get_children(u):
                (visible if self.is_visible_edge(u, v) else invisible).append((u, v))

        for u, v in visible + invisible:
            new_mag.remove_edge(u, v, "->")

        for u, v in invisible:
            other = v if u in X else u
            for neighbor in self.get_neighbors(v):
                if neighbor != other and neighbor not in X:
                    # A MAG holds at most one edge per pair, so replace any existing edge with `<>`.
                    if new_mag.has_edge(other, neighbor):
                        for edge_type in new_mag.get_edge_type(other, neighbor):
                            new_mag.remove_edge(other, neighbor, edge_type)
                    new_mag.add_edge(other, neighbor, "<>")
        return new_mag

    def upper_manipulation(self, X, inplace=False):
        """
        Return the MAG after upper manipulation of `X`.

        Every edge with an arrowhead into a node of `X` (a directed edge ``* -> X`` or a bidirected
        edge ``* <> X``) is removed; all other edges are kept.

        Parameters
        ----------
        X : set
            The nodes to manipulate.

        inplace : bool (default: False)
            If True, modify and return this graph; otherwise return a modified copy.

        Returns
        -------
        MAG

        Examples
        --------
        >>> from pgmpy.base import MAG
        >>> mag = MAG(edge_list=[("Y", "X", "->"), ("X", "Z", "->"), ("A", "X", "->")])
        >>> new_mag = mag.upper_manipulation({"X"})
        >>> new_mag.has_edge("X", "Z"), new_mag.has_edge("A", "X"), new_mag.has_edge("X", "Y")
        (True, False, False)
        """
        new_mag = self if inplace else self.copy()
        for u in X:
            for edge_type in ("<-", "<>"):
                for v in self.get_neighbors(u, edge_type):
                    new_mag.remove_edge(u, v, edge_type)
        return new_mag
