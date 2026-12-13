from collections import deque
from collections.abc import Hashable, Iterable
from itertools import combinations, product

from pgmpy.base._base import _CoreGraph


class PAG(_CoreGraph):
    """
    Class for representing Partial Ancestral Graphs (PAGs).

    A PAG represents a Markov equivalence class of maximal ancestral graphs (MAGs). Each endpoint of an edge is a tail
    (``"-"``), an arrowhead (``">"``) or a circle (``"o"``). A circle marks an endpoint that is a tail in some MAGs of
    the class and an arrowhead in others: ``"o>"`` represents ``u o-> v`` and ``"oo"`` represents ``u o-o v``. A pair
    of nodes is joined by at most one edge, and every node is observed, so the ``latents`` role cannot be assigned.

    Parameters
    ----------
    edge_list : iterable of tuples, optional
        Edges of the form ``(u, v, edge_type)`` with ``edge_type`` one of ``"--"``, ``"-o"``, ``"o-"``, ``"->"``,
        ``"<-"``, ``"o>"``, ``"<o"``, ``"<>"`` and ``"oo"``.

    exposures, outcomes : set, default=set()
        Treatment / response variables (causal-analysis roles).

    roles : dict, optional (default: None)
        A mapping of role name to node(s); equivalent to calling ``with_role`` for each entry.

    Examples
    --------
    >>> from pgmpy.base import PAG
    >>> pag = PAG(edge_list=[("A", "B", "o>"), ("B", "C", "<>")])
    >>> pag.get_marker(u="A", v="B"), pag.get_marker(u="B", v="A")
    ('>', 'o')
    >>> sorted(pag.get_edges(data=True))
    [('A', 'B', 'o>'), ('B', 'C', '<>')]

    References
    ----------
    - :footcite:t:`zhang_2008`
    - :footcite:t:`zhang_2008_completeness`
    """

    SUPPORTED_EDGE_TYPES = _CoreGraph.SUPPORTED_EDGE_TYPES
    SUPPORTS_LATENTS = False
    SUPPORTS_INVISIBLE_EDGES = True
    SUPPORTS_PARALLEL_EDGES = False

    def orient_colliders(
        self, colliders: Iterable[tuple[Hashable, Hashable, Hashable]], inplace: bool = False
    ) -> "PAG | None":
        """
        Puts arrowheads at ``w`` on the edges ``u *-* w`` and ``v *-* w`` of each collider ``(u, v, w)``.

        The other endpoints are kept, so an edge that is a collider edge at both of its endpoints becomes ``<>``.

        Parameters
        ----------
        colliders : iterable of tuples
            Triples ``(u, v, w)`` where ``w`` is adjacent to ``u`` and to ``v``.

        inplace : bool (default: False)
            If True, modify this PAG and return None; otherwise return a modified copy.

        Examples
        --------
        >>> from pgmpy.base import PAG
        >>> pag = PAG(edge_list=[("A", "B", "oo"), ("B", "C", "oo"), ("C", "D", "oo")])
        >>> pag = pag.orient_colliders(colliders=[("A", "C", "B"), ("B", "D", "C")])
        >>> sorted(pag.get_edges(data=True))
        [('A', 'B', 'o>'), ('B', 'C', '<>'), ('D', 'C', 'o>')]
        """
        pag = self if inplace else self.copy()
        for u, v, w in colliders:
            pag.set_marker(u=u, v=w, marker=">")
            pag.set_marker(u=v, v=w, marker=">")
        if not inplace:
            return pag

    def apply_orientation_rules(self, separating_sets: dict[frozenset, tuple], inplace: bool = False) -> "PAG | None":
        """
        Applies the FCI orientation rules R1-R4 and R8-R10 until no rule changes an endpoint.

        The rules assume that there is no selection bias, so the selection bias rules R5-R7 are not applied. An
        orientation that would close a directed cycle is skipped.

        Parameters
        ----------
        separating_sets : dict
            The separating set of each non-adjacent pair, keyed by ``frozenset((u, v))``. Rule 4 uses it to decide
            whether the node before the end of a discriminating path is a collider; pairs without an entry are
            skipped.

        inplace : bool (default: False)
            If True, modify this PAG and return None; otherwise return a modified copy.

        Examples
        --------
        >>> from pgmpy.base import PAG
        >>> pag = PAG(edge_list=[("A", "B", "o>"), ("B", "C", "oo")])
        >>> pag = pag.apply_orientation_rules(separating_sets={frozenset(("A", "C")): ("B",)})
        >>> sorted(pag.get_edges(data=True))
        [('A', 'B', 'o>'), ('B', 'C', '->')]

        References
        ----------
        - :footcite:t:`zhang_2008_completeness`
        """
        pag = self if inplace else self.copy()

        changed = True
        while changed:
            changed = False

            # Step 1: Rule 1. If a *-> b o-* c and a, c are not adjacent, orient b o-* c as b -> c.
            for b in pag.nodes():
                for c in list(pag.neighbors(b)):
                    if pag.get_marker(u=c, v=b) != "o":
                        continue
                    for a in pag.neighbors(b):
                        if (
                            a != c
                            and pag.get_marker(u=a, v=b) == ">"
                            and not pag.has_edge(u=a, v=c)
                            and not pag.has_path(source=c, target=b, edge_types="->")
                        ):
                            pag.set_marker(u=c, v=b, marker="-")
                            pag.set_marker(u=b, v=c, marker=">")
                            changed = True
                            break

            # Step 2: Rule 2. If a -> b *-> c or a *-> b -> c, and a *-o c, orient a *-o c as a *-> c.
            for a in pag.nodes():
                for c in list(pag.neighbors(a)):
                    if pag.get_marker(u=a, v=c) != "o":
                        continue
                    for b in pag.neighbors(a):
                        if b == c or not pag.has_edge(u=b, v=c):
                            continue
                        if (pag.has_edge(u=a, v=b, edge_type="->") and pag.get_marker(u=b, v=c) == ">") or (
                            pag.get_marker(u=a, v=b) == ">" and pag.has_edge(u=b, v=c, edge_type="->")
                        ):
                            pag.set_marker(u=a, v=c, marker=">")
                            changed = True
                            break

            # Step 3: Rule 3. If a *-> b <-* c, a *-o d o-* c, a and c are not adjacent, and d *-o b, orient d *-o b
            #         as d *-> b.
            for d in pag.nodes():
                for b in list(pag.neighbors(d)):
                    if pag.get_marker(u=d, v=b) != "o":
                        continue
                    candidates = []
                    for a in pag.neighbors(d):
                        if (
                            a != b
                            and pag.get_marker(u=a, v=d) == "o"
                            and pag.has_edge(u=a, v=b)
                            and pag.get_marker(u=a, v=b) == ">"
                        ):
                            candidates.append(a)
                    for a, c in combinations(candidates, 2):
                        if not pag.has_edge(u=a, v=c):
                            pag.set_marker(u=d, v=b, marker=">")
                            changed = True
                            break

            # Step 4: Rule 4. If <d, ..., a, b, c> is a discriminating path for b and b o-* c, orient b o-* c as
            #         b -> c when b is in the separating set of d and c, and orient a <-> b <-> c otherwise.
            for b in pag.nodes():
                for c in list(pag.neighbors(b)):
                    if pag.get_marker(u=c, v=b) != "o":
                        continue
                    for a in list(pag.neighbors(b)):
                        if a == c or pag.get_marker(u=b, v=a) != ">" or not pag.has_edge(u=a, v=c, edge_type="->"):
                            continue

                        # Step 4.1: Search back from a, through colliders that are parents of c, for the nearest
                        #           node d that is not adjacent to c.
                        start = None
                        visited = {a, b, c}
                        queue = deque()
                        for d in pag.neighbors(a):
                            if d not in visited and pag.get_marker(u=d, v=a) == ">":
                                queue.append((a, d))
                        while queue and start is None:
                            successor, d = queue.popleft()
                            if not pag.has_edge(u=d, v=c):
                                start = d
                            elif pag.has_edge(u=d, v=c, edge_type="->") and pag.get_marker(u=successor, v=d) == ">":
                                visited.add(d)
                                for predecessor in pag.neighbors(d):
                                    if predecessor not in visited and pag.get_marker(u=predecessor, v=d) == ">":
                                        queue.append((d, predecessor))

                        # Step 4.2: Orient the edges at b using the separating set of d and c.
                        if start is None or frozenset((start, c)) not in separating_sets:
                            continue
                        if b in separating_sets[frozenset((start, c))]:
                            if pag.has_path(source=c, target=b, edge_types="->"):
                                continue
                            pag.set_marker(u=c, v=b, marker="-")
                            pag.set_marker(u=b, v=c, marker=">")
                        else:
                            pag.set_marker(u=a, v=b, marker=">")
                            pag.set_marker(u=c, v=b, marker=">")
                            pag.set_marker(u=b, v=c, marker=">")
                        changed = True
                        break

            # Step 5: Rule 8. If a -> b -> c and a o-> c, orient a o-> c as a -> c.
            for a in pag.nodes():
                for c in list(pag.neighbors(a)):
                    if not pag.has_edge(u=a, v=c, edge_type="o>"):
                        continue
                    for b in pag.neighbors(a):
                        if pag.get_marker(u=b, v=a) == "-" and pag.has_edge(u=b, v=c, edge_type="->"):
                            pag.set_marker(u=c, v=a, marker="-")
                            changed = True
                            break

            # Step 6: Rule 9. If a o-> c and <a, b, ..., c> is an uncovered potentially directed path with b and c
            #         not adjacent, orient a o-> c as a -> c.
            for a in pag.nodes():
                for c in list(pag.neighbors(a)):
                    if not pag.has_edge(u=a, v=c, edge_type="o>") or pag.has_path(source=c, target=a, edge_types="->"):
                        continue
                    for b in pag.neighbors(a):
                        if (
                            b != c
                            and not pag.has_edge(u=b, v=c)
                            and pag._has_uncovered_pd_path(source=a, first=b, target=c)
                        ):
                            pag.set_marker(u=c, v=a, marker="-")
                            changed = True
                            break

            # Step 7: Rule 10. If a o-> c, b -> c <- d, and there are uncovered potentially directed paths from a to b
            #         and from a to d whose second nodes are distinct and not adjacent, orient a o-> c as a -> c.
            for a in pag.nodes():
                for c in list(pag.neighbors(a)):
                    if (
                        not pag.has_edge(u=a, v=c, edge_type="o>")
                        or len(pag.get_parents(nodes=c)) < 2
                        or pag.has_path(source=c, target=a, edge_types="->")
                    ):
                        continue

                    # Step 7.1: For each parent of c, collect the second nodes of the uncovered potentially directed
                    #           paths from a to it.
                    second_nodes = []
                    for parent in pag.get_parents(nodes=c):
                        starts = set()
                        for first in pag.neighbors(a):
                            if first != c and pag._has_uncovered_pd_path(source=a, first=first, target=parent):
                                starts.add(first)
                        second_nodes.append(starts)

                    # Step 7.2: Orient a -> c if two parents are reached through distinct, non-adjacent second nodes.
                    orient = False
                    for starts_b, starts_d in combinations(second_nodes, 2):
                        for mu, omega in product(starts_b, starts_d):
                            if mu != omega and not pag.has_edge(u=mu, v=omega):
                                orient = True
                    if orient:
                        pag.set_marker(u=c, v=a, marker="-")
                        changed = True

        if not inplace:
            return pag
