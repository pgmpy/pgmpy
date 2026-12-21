import itertools
import warnings
from collections.abc import Hashable, Iterable, Iterator
from typing import TYPE_CHECKING

import networkx as nx

from pgmpy import logger
from pgmpy.base._base import _CoreGraph
from pgmpy.utils._warnings import _warn_external

if TYPE_CHECKING:
    from pgmpy.base import DAG


class PDAG(_CoreGraph):
    """
    Class for representing PDAGs (also known as CPDAGs). PDAGs are the equivalence classes of DAGs
    and contain both directed (``"->"``) and undirected (``"--"``) edges.

    Built on :class:`~pgmpy.base._base._CoreGraph`, restricted to directed/undirected edges via
    ``SUPPORTED_EDGE_TYPES``.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges of the form ``(u, v, edge_type)`` with ``edge_type`` one of ``"->"``, ``"<-"``, ``"--"``.

    latents : set, default=set()
        Set of latent (unobserved) variables.

    exposures, outcomes : set, default=set()
        Treatment / response variables (causal-analysis roles).

    roles : dict, optional (default: None)
        A mapping of role name to node(s); equivalent to calling ``with_role`` for each entry.

    Examples
    --------
    >>> from pgmpy.base import PDAG
    >>> pdag = PDAG(edge_list=[("A", "C", "->"), ("D", "C", "->"), ("B", "A", "--")], latents=["A"])
    >>> sorted(pdag.directed_edges)
    [('A', 'C'), ('D', 'C')]
    >>> sorted(pdag.undirected_edges)
    [('A', 'B')]
    >>> pdag.latents
    {'A'}
    """

    SUPPORTED_EDGE_TYPES = frozenset(["->", "<-", "--"])
    SUPPORTS_LATENTS = True
    SUPPORTS_INVISIBLE_EDGES = False
    SUPPORTS_PARALLEL_EDGES = False

    @property
    def directed_edges(self) -> set[tuple]:
        """The set of directed edges ``(u, v)`` (meaning ``u -> v``)."""
        return {(u, v) for u, v, _ in self.get_edges(edge_types={"->"})}

    @property
    def undirected_edges(self) -> set[tuple]:
        """The set of undirected edges, each as a sorted ``(u, v)`` tuple."""
        return {tuple(sorted((u, v))) for u, v, _ in self.get_edges(edge_types={"--"})}

    def chain_component(self, node) -> set:
        """Returns the chain component of `node`: all nodes reachable through undirected (``"--"``) edges."""
        return self.get_reachable_nodes(node, "--")

    def is_clique(self, nodes) -> bool:
        """Whether every pair of `nodes` is joined by an undirected (``"--"``) edge."""
        return all(self.has_edge(u, v, "--") for u, v in itertools.combinations(nodes, 2))

    def has_semidirected_path(self, source, target, blocked_nodes=None, ignore_direct_edge=False) -> bool:
        """
        Returns True if there is a semi-directed path from `source` to `target`, i.e. a path that
        follows directed edges forward and undirected edges in either direction.

        Parameters
        ----------
        source, target : Hashable
            The endpoints of the path.

        blocked_nodes : iterable, optional
            Nodes not allowed on the path.

        ignore_direct_edge : bool
            If True, ignore the direct ``source -> target`` step.
        """
        blocked_nodes = set() if blocked_nodes is None else set(blocked_nodes)
        if (source in blocked_nodes) or (target in blocked_nodes):
            return False
        if source == target:
            return True
        if not (self.has_node(source) and self.has_node(target)):
            return False

        # Forward directed (`->`) edges and undirected (`--`) edges, both read from `node`'s endpoint.
        visited = {source}
        stack = [source]
        while stack:
            node = stack.pop()
            for child in self.get_neighbors(node, {"->", "--"}):
                if child in visited or child in blocked_nodes:
                    continue
                if ignore_direct_edge and node == source and child == target:
                    continue
                if child == target:
                    return True
                visited.add(child)
                stack.append(child)
        return False

    def is_dconnected(self, start: Hashable, end: Hashable, observed: Iterable[Hashable] | None = None) -> bool:
        """
        Returns True if `start` and `end` are d-connected given `observed` in every DAG that the PDAG represents.

        The PDAG must be a CPDAG or a maximally oriented PDAG, whose DAGs all have the same d-separations. These are
        read from the PDAG along definite-status paths: every node on the path is a collider (``a -> w <- b``) or a
        definite non-collider (``a <- w``, ``w -> b``, or ``a -- w -- b`` with ``a`` and ``b`` not adjacent).

        Parameters
        ----------
        start, end : Hashable
            The nodes between which to check the d-connection.

        observed : iterable, optional
            The nodes to condition on.

        Examples
        --------
        >>> from pgmpy.base import PDAG
        >>> pdag = PDAG(edge_list=[("A", "B", "--"), ("B", "C", "--"), ("C", "D", "->"), ("E", "D", "->")])
        >>> pdag.is_dconnected(start="A", end="C")
        True
        >>> pdag.is_dconnected(start="A", end="C", observed=["B"])
        False
        >>> pdag.is_dconnected(start="A", end="E")
        False
        >>> pdag.is_dconnected(start="A", end="E", observed=["D"])
        True

        References
        ----------
        - :footcite:t:`perkovic_2017`
        """
        observed = set() if observed is None else set(observed)
        observed_ancestors = self.get_ancestors(list(observed))

        # Step 1: An observed node is d-connected to no node, and an unobserved node is d-connected to itself.
        if start in observed or end in observed:
            return False
        if start == end:
            return True

        # Step 2: Start from every edge out of `start`. A state (a, w) is a path that ends with the edge a - w.
        visited = set()
        to_visit = []
        for neighbor in self.get_neighbors(start):
            if neighbor == end:
                return True
            visited.add((start, neighbor))
            to_visit.append((start, neighbor))

        # Step 3: Extend a path a - w with an edge w - b if w is a collider with a descendant in `observed`, or a
        #         definite non-collider not in `observed`.
        while to_visit:
            a, w = to_visit.pop()
            parents = self.get_parents(w)
            children = self.get_children(w)
            for b in self.get_neighbors(w):
                if b == a:
                    continue
                if a in parents and b in parents:
                    is_open = w in observed_ancestors
                elif (
                    a in children
                    or b in children
                    or (self.has_edge(a, w, "--") and self.has_edge(w, b, "--") and not self.has_edge(a, b))
                ):
                    is_open = w not in observed
                else:
                    is_open = False

                if is_open:
                    if b == end:
                        return True
                    if (w, b) not in visited:
                        visited.add((w, b))
                        to_visit.append((w, b))
        return False

    def orient_undirected_edge(self, u, v, inplace=False):
        """
        Orients an undirected edge ``u - v`` as ``u -> v``.

        Parameters
        ----------
        u, v : Hashable
            The node names.

        inplace : bool (default: False)
            If True, modify this PDAG and return None; otherwise return a modified copy.
        """
        pdag = self if inplace else self.copy()
        if not pdag.has_edge(u, v, "--"):
            raise ValueError(f"Undirected Edge {u} - {v} not present in the PDAG.")
        pdag.replace_edge(u, v, "--", "->")
        if not inplace:
            return pdag

    def has_acyclic_extension(self) -> bool:
        """Returns True if the PDAG admits an acyclic DAG extension."""
        if not self.undirected_edges:
            return not self.has_directed_cycle()
        return nx.is_directed_acyclic_graph(self.to_dag())

    def apply_meeks_rules(self, apply_r4=False, inplace=False, debug=False):
        """
        Applies Meek's rules to orient the undirected edges of the PDAG, returning a (maximally
        oriented) CPDAG.

        Parameters
        ----------
        apply_r4 : bool (default: False)
            If True, applies Rules 1-4; otherwise only Rules 1-3.

        inplace : bool (default: False)
            If True, modify this PDAG and return None; otherwise return a modified copy.

        debug : bool (default: False)
            If True, log the rules being applied.

        Examples
        --------
        >>> from pgmpy.base import PDAG
        >>> pdag = PDAG(edge_list=[("A", "B", "->"), ("B", "C", "--")])
        >>> pdag = pdag.apply_meeks_rules()
        >>> sorted(pdag.directed_edges)
        [('A', 'B'), ('B', 'C')]
        """
        pdag = self if inplace else self.copy()

        changed = True
        while changed:
            changed = False

            # Rule 1: X -> Y - Z, X not adj Z, no cycle, no new unshielded collider  =>  Y -> Z
            for y in pdag.nodes():
                for x in pdag.get_parents(y):
                    for z in pdag.get_neighbors(y, "--"):
                        if (
                            (not pdag.has_edge(x, z))
                            and (not pdag._check_new_unshielded_collider(y, z))
                            and (not nx.has_path(pdag.get_directed_graph(), z, y))
                        ):
                            pdag.orient_undirected_edge(y, z, inplace=True)
                            changed = True
                            if debug:
                                logger.debug(f"Applying Rule 1: {x} -> {y} - {z} => {x} -> {y} -> {z}")

            # Rule 2: X -> Z -> Y and X - Y  =>  X -> Y
            for z in pdag.nodes():
                for x in pdag.get_parents(z):
                    for y in pdag.get_children(z):
                        if pdag.has_edge(x, y, "--"):
                            pdag.orient_undirected_edge(x, y, inplace=True)
                            changed = True
                            if debug:
                                logger.debug(f"Applying Rule 2: {x} -> {z} -> {y} and {x} - {y} => {x} -> {y}")

            # Rule 3: X - {Y, Z, W} and {Z, Y} -> W  =>  X -> W
            for x in pdag.nodes():
                undirected_nbs = pdag.get_neighbors(x, "--")
                if len(undirected_nbs) < 3:
                    continue
                for y, z, w in itertools.permutations(undirected_nbs, 3):
                    if (
                        pdag.has_edge(y, w, "->")
                        and pdag.has_edge(z, w, "->")
                        and not pdag.has_edge(y, z)  # the two parents of w must be non-adjacent
                        and not nx.has_path(pdag.get_directed_graph(), w, x)  # x->w must not close a cycle
                    ):
                        pdag.orient_undirected_edge(x, w, inplace=True)
                        changed = True
                        if debug:
                            logger.debug(f"Applying Rule 3: {x} - {y}, {z}, {w} and {y}, {z} -> {w} => {x} -> {w}")
                        break

            # Rule 4: d -> c -> b, a - {b, c, d}, b not adj d  =>  a -> b
            if apply_r4:
                for c in pdag.nodes():
                    for b in pdag.get_children(c):
                        for d in pdag.get_parents(c):
                            if b == d or pdag.has_edge(b, d):
                                continue
                            cand = pdag.get_neighbors(b, "--").intersection(
                                pdag.get_neighbors(c),
                                pdag.get_neighbors(d, "--"),
                            )
                            for a in cand:
                                if nx.has_path(pdag.get_directed_graph(), b, a):
                                    continue  # orienting a -> b would close a directed cycle
                                pdag.orient_undirected_edge(a, b, inplace=True)
                                changed = True
                                break
        if not inplace:
            return pdag

    def enumerate_dags(self, max_dags: int | float = float("inf")) -> Iterator["DAG"]:
        """
        Yield every DAG represented by the PDAG, each exactly once.

        These are the consistent extensions of the PDAG: DAGs with the same skeleton and v-structures that keep its
        directed edges. For a CPDAG, they are the DAGs of its Markov equivalence class. They are listed with MCS-ENUM
        (Wienöbst et al., 2023), which orients the undirected edges along Maximum Cardinality Search (MCS) orders of
        the vertices, and only follows the orders that give a new DAG.

        Parameters
        ----------
        max_dags : int or float (default: inf)
            The maximum number of DAGs to yield.

        Yields
        ------
        pgmpy.base.DAG
            A DAG represented by the PDAG, with the same roles (e.g. latents) as the PDAG. Nothing is yielded if the
            PDAG has no consistent extension.

        See Also
        --------
        to_dag : Returns one DAG represented by the PDAG.

        References
        ----------
        - :footcite:t:`wienobst_2023`

        Examples
        --------
        >>> from pgmpy.base import PDAG
        >>> pdag = PDAG([("A", "B", "--"), ("B", "C", "--"), ("C", "D", "->")])
        >>> sorted(pdag.undirected_edges), sorted(pdag.directed_edges)
        ([('A', 'B'), ('B', 'C')], [('C', 'D')])
        >>> for dag in pdag.enumerate_dags():
        ...     print(sorted(dag.edges()))
        [('A', 'B'), ('B', 'C'), ('C', 'D')]
        [('B', 'A'), ('B', 'C'), ('C', 'D')]
        [('B', 'A'), ('C', 'B'), ('C', 'D')]
        """
        from pgmpy.base import DAG

        if max_dags <= 0:
            return

        # Step 1: Dor and Tarsi's algorithm (`to_dag`) finds a consistent extension whenever one exists. If its DAG
        #         is cyclic or does not have the v-structures of the PDAG, there is no consistent extension, and
        #         nothing is yielded instead of `to_dag`'s warning.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="PDAG has no consistent extension", category=UserWarning)
            extension = self.to_dag()
        pdag_v_structures = {
            (frozenset((x, y)), node)
            for node in self.nodes()
            for x, y in itertools.combinations(self.get_parents(node), 2)
            if not self.has_edge(x, y)
        }
        extension_v_structures = {
            (frozenset(parents), node) for node, pairs in extension.get_immoralities().items() for parents in pairs
        }
        if not nx.is_directed_acyclic_graph(extension) or pdag_v_structures != extension_v_structures:
            return

        # Step 2: Orient every edge that Meek's rules can orient. The undirected components of the result are the
        #         buckets, and each DAG comes from orienting the undirected edges of every bucket along an MCS order.
        mpdag = self.apply_meeks_rules(apply_r4=True)
        bucket_of = {}
        for i, bucket in enumerate(nx.connected_components(nx.Graph(list(mpdag.undirected_edges)))):
            bucket_of.update(dict.fromkeys(bucket, i))
        vertices = [node for node in mpdag.nodes() if node in bucket_of]

        # Step 3: Inside a bucket, MCS counts every adjacency, and a vertex can only be visited after its parents in
        #         the bucket (always true in a CPDAG, whose buckets have no directed edges).
        neighbors = {v: [w for w in mpdag.neighbors(v) if bucket_of.get(w) == bucket_of[v]] for v in vertices}
        children = {v: [w for w in neighbors[v] if mpdag.has_edge(v, w, "->")] for v in vertices}
        n_parents = {v: sum(mpdag.has_edge(w, v, "->") for w in neighbors[v]) for v in vertices}

        # Step 4: Every vertex starts with MCS label 0. `label_sets[i]` holds the unvisited vertices with label i.
        #         MCS-ENUM (Algorithms 1 and 6 of the paper) runs with an explicit stack instead of recursion, so
        #         large buckets do not hit Python's recursion limit. Each frame is [label, vertices to branch on,
        #         number of them tried so far].
        label = dict.fromkeys(vertices, 0)
        label_sets = [dict.fromkeys(vertices)] + [{} for _ in vertices]
        order, frames, top, n_dags, new_vertex_visited = [], [], 0, 0, True
        roles = self.get_role_dict()

        while True:
            if new_vertex_visited and len(order) == len(vertices):
                # Step 5: The order is complete. Orient each undirected edge from its earlier to its later vertex.
                position = {v: i for i, v in enumerate(order)}
                dag = DAG(
                    list(mpdag.directed_edges)
                    + [(u, v) if position[u] < position[v] else (v, u) for u, v in mpdag.undirected_edges]
                )
                dag.add_nodes_from(self.nodes())
                for role, variables in roles.items():
                    dag.with_role(role=role, variables=variables, inplace=True)
                yield dag
                n_dags += 1
                if n_dags >= max_dags:
                    return
            elif new_vertex_visited:
                # Step 6: Take the unvisited vertices with the highest label, and keep those with no unvisited parent.
                #         Branch on the first of them and on each one reachable from it through the others. These
                #         give different DAGs, while the remaining ones would only repeat them (Lemma 1 of the paper).
                while not label_sets[top]:
                    top -= 1
                candidates = [v for v in label_sets[top] if n_parents[v] == 0]
                branch = [candidates[0]]
                unreached = set(candidates[1:])
                for v in branch:
                    for w in neighbors[v]:
                        if w in unreached:
                            unreached.remove(w)
                            branch.append(w)
                frames.append([top, branch, 0])

            if not frames:
                return
            frame_top, branch, n_tried = frames[-1]

            # Step 7: Undo the visit of the vertex this frame tried last.
            if n_tried > 0:
                v = branch[n_tried - 1]
                for w in children[v]:
                    n_parents[w] += 1
                for w in neighbors[v]:
                    if w in label_sets[label[w]]:
                        del label_sets[label[w]][w]
                        label[w] -= 1
                        label_sets[label[w]][w] = None
                order.pop()
                label_sets[frame_top][v] = None

            # Step 8: Visit the next vertex of the frame: raise the labels of its unvisited neighbors and release its
            #         children. When the frame has no vertex left, go back to the previous frame.
            if n_tried == len(branch):
                frames.pop()
                new_vertex_visited = False
                continue
            v = branch[n_tried]
            frames[-1][2] = n_tried + 1
            del label_sets[frame_top][v]
            order.append(v)
            for w in neighbors[v]:
                if w in label_sets[label[w]]:
                    del label_sets[label[w]][w]
                    label[w] += 1
                    label_sets[label[w]][w] = None
            for w in children[v]:
                n_parents[w] -= 1
            top, new_vertex_visited = frame_top + 1, True

    def to_cpdag(self):
        """Returns the CPDAG corresponding to one DAG extension of the PDAG."""
        from pgmpy.base import DAG

        if self.undirected_edges:
            dag = self.to_dag()
        else:
            dag = DAG()
            dag.add_nodes_from(self.nodes())
            dag.add_edges_from(self.directed_edges)
            dag.latents = self.latents

        cpdag = dag.to_pdag()
        for role, variables in self.get_role_dict().items():
            cpdag.with_role(role=role, variables=variables, inplace=True)
        return cpdag

    def to_dag(self) -> "DAG":
        """
        Returns one possible DAG represented by this PDAG, with its roles.

        Returns
        -------
        pgmpy.base.DAG

        Warns
        -----
        UserWarning
            If no consistent extension exists. Remaining undirected edges are
            oriented arbitrarily, preserving the skeleton and directed edges
            but potentially changing the v-structures.

        References
        ----------
        - :footcite:t:`dor_tarsi_1992`
        """
        from pgmpy.base import DAG

        dag = DAG()
        dag.add_nodes_from(self.nodes())
        dag.add_edges_from(self.directed_edges)
        for role, variables in self.get_role_dict().items():
            dag.with_role(role=role, variables=variables, inplace=True)

        pdag = self.copy()
        while pdag.number_of_nodes() > 0:
            # Find a node with no directed outgoing edge whose undirected neighbours are either empty
            # or whose undirected neighbours + neighbours are mutually adjacent.
            found = False
            for x in sorted(pdag.nodes()):
                undirected_neighbors = pdag.get_neighbors(x, "--")
                neighbors_are_adjacent = all(
                    pdag.has_edge(y, z) for z in pdag.get_neighbors(x) for y in undirected_neighbors if not y == z
                )

                if not pdag.get_children(x) and (not undirected_neighbors or neighbors_are_adjacent):
                    found = True
                    for y in pdag.get_neighbors(x, "--"):
                        dag.add_edge(y, x)
                    pdag.remove_node(x)
                    break

            if not found:
                _warn_external(
                    "PDAG has no consistent extension preserving its directed edges "
                    "and v-structures. Remaining undirected edges are being oriented "
                    "arbitrarily; the returned DAG may have different v-structures.",
                    UserWarning,
                )
                for x, y in pdag.get_edges(data=False):
                    if dag.has_edge(x, y) or dag.has_edge(y, x):
                        continue
                    try:
                        dag.add_edge(x, y)
                    except ValueError:
                        # x -> y would close a cycle; the reverse is acyclic, so keep the edge as y -> x
                        dag.add_edge(y, x)
                break
        return dag
