from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable, Sequence
from os import PathLike
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd

from pgmpy import logger
from pgmpy.base._mixin_roles import _GraphRolesMixin
from pgmpy.ci_tests import BaseCITest, get_ci_test
from pgmpy.independencies import Independencies
from pgmpy.utils._random import _rename_to_rng
from pgmpy.utils._warnings import _warn_external
from pgmpy.utils.parser import parse_dagitty, parse_lavaan

if TYPE_CHECKING:
    from pgmpy.base import ADMG


class DAG(_GraphRolesMixin, nx.DiGraph):
    """Directed Graphical Model, graph with vertex roles.

    Each node in the graph can represent either a random variable, ``Factor``,
    or a cluster of random variables. Edges in the graph represent the
    dependencies between these.

    Abstract roles can be assigned to nodes in the graph, such as
    exposures, outcomes, adjustment sets, etc. These roles are used, or created,
    by algorithms that use the graph, such as causal inference,
    causal discovery, causal prediction.

    Parameters
    ----------
    ebunch : input graph, optional
        Data to initialize graph. If None (default) an empty
        graph is created.  The data can be any format that is supported
        by the to_networkx_graph() function, currently including edge list,
        dict of dicts, dict of lists, NetworkX graph, 2D NumPy array, SciPy
        sparse matrix, or PyGraphviz graph.

    latents : set of nodes, default=set()
        A set of latent variables in the graph. These are not observed
        variables but are used to represent unobserved confounding or
        other latent structures.

    exposures : set, default=set()
        Set of exposure variables in the graph. These are the variables
        that represent the treatment or intervention being studied in a
        causal analysis. Default is an empty set.

    outcomes : set, default=set()
        Set of outcome variables in the graph. These are the variables
        that represent the response or dependent variables being studied
        in a causal analysis. Default is an empty set.

    roles : dict, optional (default: None)
        A dictionary mapping roles to node names.
        The keys are roles, and the values are role names (strings or iterables of str).
        If provided, this will automatically assign roles to the nodes in the graph.
        Passing a key-value pair via ``roles`` is equivalent to calling
        ``with_role(role, variables)`` for each key-value pair in the dictionary.

    Examples
    --------
    Create an empty DAG with no nodes and no edges

    >>> from pgmpy.base import DAG
    >>> G = DAG()

    Edges and vertices can be passed to the constructor as an edge list.

    >>> G = DAG([("a", "b"), ("b", "c")])

    G can be also grown incrementally, in several ways:

    **Nodes:**

    Add one node at a time:

    >>> G.add_node("a")

    Add the nodes from any container (a list, set or tuple or the nodes
    from another graph).

    >>> G.add_nodes_from(["a", "b"])

    **Edges:**

    G can also be grown by adding edges.

    Add one edge,

    >>> G.add_edge(u="a", v="b")

    a list of edges,

    >>> G.add_edges_from(ebunch=[("a", "b"), ("b", "c")])

    If some edges connect nodes not yet in the model, the nodes
    are added automatically. There are no errors when adding
    nodes or edges that already exist.

    **Shortcuts:**

    Many common graph features allow python syntax for speed reporting.

    >>> "a" in G  # check if node in graph
    True
    >>> len(G)  # number of nodes in graph
    3

    Roles can be assigned to nodes in the graph at construction or using methods.

    At construction:

    >>> G = DAG(
    ...     ebunch=[("U", "X"), ("X", "M"), ("M", "Y"), ("U", "Y")],
    ...     roles={"exposures": "X", "outcomes": "Y"},
    ... )

    Roles can also be assigned after creation using the ``with_role`` method.

    >>> G = G.with_role("adjustment", {"U", "M"})

    Vertices of a specific role can be retrieved using the ``get_role`` method.

    >>> G.get_role("exposures")
    ['X']
    >>> G.get_role("adjustment")
    ['U', 'M']

    **Latents:**
        Latent variables can be managed using the `latents` parameter at
        initialization or by assigning the "latents" role to nodes. The
        `latents` parameter is a convenient shortcut for `roles={'latents': ...}`.

    Create a graph with initial latent variables 'U' and 'V', and exposure 'X':

    >>> from pgmpy.base import DAG
    >>> G = DAG(
    ...     ebunch=[("U", "X"), ("X", "M"), ("M", "Y"), ("U", "Y"), ("V", "M")],
    ...     latents={"U", "V"},
    ...     exposures={"X"},
    ... )
    >>> sorted(G.latents)
    ['U', 'V']
    >>> G.exposures
    {'X'}

    Add a new latent variable 'Z' using the role system:

    >>> G.add_node("Z")
    >>> G.with_role(role="latents", variables="Z", inplace=True)
    >>> sorted(G.latents)
    ['U', 'V', 'Z']

    You can also check for latents using the `get_role` method:

    >>> sorted(G.get_role(role="latents"))
    ['U', 'V', 'Z']

    Remove a latent variable from the role:

    >>> G.without_role(role="latents", variables="V", inplace=True)
    >>> sorted(G.latents)
    ['U', 'Z']
    """

    SUPPORTS_LATENTS = True

    def __init__(
        self,
        ebunch: Iterable[tuple[Hashable, Hashable]] | None = None,
        latents: set[Hashable] | None = None,
        exposures: set[Hashable] | None = None,
        outcomes: set[Hashable] | None = None,
        roles: dict[str, Iterable] | None = None,
    ) -> None:
        super().__init__(ebunch)

        self._check_cycles()

        self.latents = set(latents) if latents is not None else set()
        self.exposures = set(exposures) if exposures is not None else set()
        self.outcomes = set(outcomes) if outcomes is not None else set()

        if roles is None:
            roles = {}
        elif not isinstance(roles, dict):
            raise TypeError("Roles must be provided as a dictionary.")

        # set the roles to the vertices as networkx attributes
        for role, vars in roles.items():
            self.with_role(role=role, variables=vars, inplace=True)

    def _check_cycles(self):
        """Checks if the graph has cycles.

        Raises
        ------
        ValueError
            If the graph has cycles.
        """
        cycles = []
        try:
            cycles = list(nx.find_cycle(self))
        except nx.NetworkXNoCycle:
            pass
        else:
            out_str = "Cycles are not allowed in a DAG."
            out_str += "\nEdges indicating the path taken for a loop: "
            out_str += "".join([f"({u},{v}) " for (u, v) in cycles])
            raise ValueError(out_str)

    @classmethod
    def from_lavaan(
        cls,
        string: str | None = None,
        filename: str | PathLike | None = None,
    ) -> DAG:
        """
        Initializes a `DAG` instance using lavaan syntax.

        Parameters
        ----------
        string: str (default: None)
            A `lavaan` style multiline set of regression equation representing the model.
            Refer http://lavaan.ugent.be/tutorial/syntax1.html for details.

        filename: str (default: None)
            The filename of the file containing the model in lavaan syntax.

        Warns
        -----
        UserWarning
            If residual correlations are ignored when constructing the DAG.

        Examples
        --------
        """
        if filename:
            with open(filename) as f:
                lavaan_str = f.readlines()
        elif string:
            lavaan_str = string.split("\n")
        else:
            raise ValueError("Either `filename` or `string` need to be specified")
        ebunch, latents, err_corr, _ = parse_lavaan(lavaan_str)
        if err_corr:
            _warn_external(
                f"Residual correlations {err_corr} are ignored in DAG. Use the SEM class to keep them.",
                UserWarning,
            )
        return cls(ebunch=ebunch, latents=latents)

    @classmethod
    def from_dagitty(cls, string=None, filename=None) -> DAG:
        """
        Initializes a `DAG` instance using DAGitty syntax.

        Creates a `DAG` from the dagitty string. If parameter `beta` is specified in the DAGitty
        string, the method returns a `LinearGaussianBayesianNetwork` instead of a plain `DAG`.

        Parameters
        ----------
        string: str (default: None)
            A `DAGitty` style multiline set of regression equation representing the model.
            Refer https://www.dagitty.net/manual-3.x.pdf#page=3.58 and
            https://github.com/jtextor/dagitty/blob/7a657776dc8f5e5ba4e323edb028e2c2aaf29327/gui/js/dagitty.js#L3417

        filename: str (default: None)
            The filename of the file containing the model in DAGitty syntax.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG.from_dagitty(
        ...     "dag{'carry matches' [latent] cancer [outcome] smoking -> 'carry matches' [beta=0.2] "
        ...     "smoking -> cancer [beta=0.5] 'carry matches' -> cancer }"
        ... )

        Creating a Linear Gaussian Bayesian network from dagitty:

        >>> from pgmpy.base import DAG
        >>> from pgmpy.models import LinearGaussianBayesianNetwork as LGBN

        # Specifying beta creates a LinearGaussianBayesianNetwork instance
        >>> dag = DAG.from_dagitty("dag{X -> Y [beta=0.3] Y -> Z [beta=0.1]}")
        >>> data = dag.simulate(n_samples=int(1e4))

        >>> from pgmpy.base import DAG
        >>> from pgmpy.models import LinearGaussianBayesianNetwork as LGBN
        """
        if filename:
            with open(filename) as f:
                dagitty_str = f.readlines()
        elif string:
            dagitty_str = string.split("\n")
        else:
            raise ValueError("Either `filename` or `string` need to be specified")

        ebunch, roles, coefs, nodes = parse_dagitty(dagitty_str)
        if len(coefs) == 0:
            dag = cls(ebunch=ebunch, roles=roles)
            dag.add_nodes_from(nodes)
            return dag
        else:
            from pgmpy.factors.continuous import LinearGaussianCPD
            from pgmpy.models import LinearGaussianBayesianNetwork

            lgbn = LinearGaussianBayesianNetwork(ebunch=ebunch, roles=roles)
            lgbn.add_nodes_from(nodes)

            std = 1
            intercept = 0

            rng = np.random.default_rng()
            cpds = []
            for i, var in enumerate(lgbn.nodes()):
                parents = lgbn.get_parents(var)
                if var not in coefs:
                    coefs[var] = {}

                beta = rng.normal(loc=0, scale=1, size=(len(parents) + 1))
                beta[0] = intercept

                for i, ev in enumerate(parents):
                    if ev in coefs[var]:
                        beta[i + 1] = coefs[var][ev]

                cpd = LinearGaussianCPD(
                    variable=var,
                    beta=beta,
                    std=std,
                    evidence=parents,
                )

                cpds.append(cpd)
            lgbn.add_cpds(*cpds)

            return lgbn

    def add_edge(self, u: Hashable, v: Hashable, weight: int | float | None = None):
        """
        Add an edge between u and v.

        The nodes u and v will be automatically added if they are not already in the graph.

        Parameters
        ----------
        u, v : nodes
            Nodes can be any hashable Python object.

        weight: int, float (default=None)
            The weight of the edge

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> G = DAG()
        >>> G.add_nodes_from(["Alice", "Bob", "Charles"])
        >>> G.add_edge(u="Alice", v="Bob")
        >>> G.nodes()
        NodeView(('Alice', 'Bob', 'Charles'))
        >>> G.edges()
        OutEdgeView([('Alice', 'Bob')])

        When the node is not already present in the graph:

        >>> G.add_edge(u="Alice", v="Ankur")
        >>> sorted(G.nodes())
        ['Alice', 'Ankur', 'Bob', 'Charles']
        >>> sorted(G.edges())
        [('Alice', 'Ankur'), ('Alice', 'Bob')]

        Adding edges with weight:

        >>> G.add_edge("Ankur", "Maria", weight=0.1)
        >>> G.edges["Ankur", "Maria"]
        {'weight': 0.1}
        """
        super().add_edge(u, v, weight=weight)

    def add_edges_from(
        self,
        ebunch: Iterable[tuple[Hashable, Hashable]],
        weights: list[float] | tuple[float] | None = None,
    ):
        """
        Add all the edges in ebunch.

        If nodes referred in the ebunch are not already present, they
        will be automatically added. Node names can be any hashable python
        object.

        **The behavior of adding weights is different than networkx.**

        Parameters
        ----------
        ebunch : container of edges
            Each edge given in the container will be added to the graph.
            The edges must be given as 2-tuples (u, v).

        weights: list, tuple (default=None)
            A container of weights (int, float). The weight value at index i
            is associated with the edge at index i.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> G = DAG()
        >>> G.add_nodes_from(["Alice", "Bob", "Charles"])
        >>> G.add_edges_from([("Alice", "Bob"), ("Bob", "Charles")])
        >>> G.nodes()
        NodeView(('Alice', 'Bob', 'Charles'))
        >>> G.edges()
        OutEdgeView([('Alice', 'Bob'), ('Bob', 'Charles')])

        When the node is not already in the model:

        >>> G.add_edges_from([("Alice", "Ankur")])
        >>> sorted(G.nodes())
        ['Alice', 'Ankur', 'Bob', 'Charles']
        >>> sorted(G.edges())
        [('Alice', 'Ankur'), ('Alice', 'Bob'), ('Bob', 'Charles')]

        Adding edges with weights:

        >>> G.add_edges_from(
        ...     [("Ankur", "Maria"), ("Maria", "Mason")], weights=[0.3, 0.5]
        ... )
        >>> G.edges["Ankur", "Maria"]
        {'weight': 0.3}
        >>> G.edges["Maria", "Mason"]
        {'weight': 0.5}

        or

        >>> G.add_edges_from([("Ankur", "Maria", 0.3), ("Maria", "Mason", 0.5)])
        """
        ebunch = list(ebunch)

        if weights:
            if len(ebunch) != len(weights):
                raise ValueError("The number of elements in ebunch and weightsshould be equal")
            for index in range(len(ebunch)):
                self.add_edge(ebunch[index][0], ebunch[index][1], weight=weights[index])
        else:
            for edge in ebunch:
                if len(edge) == 2:
                    self.add_edge(edge[0], edge[1])
                else:
                    self.add_edge(edge[0], edge[1], edge[2])

    def get_parents(self, nodes: Hashable | Iterable[Hashable]):
        """
        Returns the parents of a node, or the union of parents over an iterable of nodes.

        A single node (``str``/``int``/``tuple``) returns a ``list`` of its parents (backward
        compatible); a list or set of nodes returns the ``set`` union of their parents. Throws an
        error if the node is not present in the graph.

        Parameters
        ----------
        nodes: hashable, or iterable of hashable
            The node (or collection of nodes) whose parents would be returned.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> G = DAG(ebunch=[("diff", "grade"), ("intel", "grade")])
        >>> G.get_parents("grade")
        ['diff', 'intel']
        >>> G.get_parents(["grade", "intel"]) == {"diff", "intel"}
        True
        """
        if isinstance(nodes, (list, set, frozenset)):
            return set().union(*(set(self.predecessors(n)) for n in nodes))
        return list(self.predecessors(nodes))

    def moralize(self):
        """
        Removes all the immoralities in the DAG and creates a moral
        graph (UndirectedGraph).

        A v-structure X->Z<-Y is an immorality if there is no directed edge
        between X and Y.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> G = DAG(ebunch=[("diff", "grade"), ("intel", "grade")])
        >>> moral_graph = G.moralize()
        >>> sorted(list(moral_graph.edges()))
        [('diff', 'grade'), ('diff', 'intel'), ('grade', 'intel')]
        """
        from pgmpy.base import UndirectedGraph

        moral_graph = UndirectedGraph()
        moral_graph.add_nodes_from(self.nodes())
        moral_graph.add_edges_from(self.to_undirected().edges())

        for node in self.nodes():
            moral_graph.add_edges_from(itertools.combinations(self.get_parents(node), 2))

        return moral_graph

    def get_leaves(self):
        """
        Returns a list of leaves of the graph.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> graph = DAG([("A", "B"), ("B", "C"), ("B", "D")])
        >>> graph.get_leaves()
        ['C', 'D']
        """
        return [node for node, out_degree in self.out_degree_iter() if out_degree == 0]

    def out_degree_iter(self, nbunch=None, weight=None):
        return iter(self.out_degree(nbunch, weight))

    def in_degree_iter(self, nbunch=None, weight=None):
        return iter(self.in_degree(nbunch, weight))

    def get_roots(self):
        """
        Returns a list of roots of the graph.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> graph = DAG([("A", "B"), ("B", "C"), ("B", "D"), ("E", "B")])
        >>> graph.get_roots()
        ['A', 'E']
        """
        return [node for node, in_degree in dict(self.in_degree()).items() if in_degree == 0]

    def get_children(self, nodes: Hashable | Iterable[Hashable]):
        """
        Returns the children of a node, or the union of children over an iterable of nodes.

        A single node (``str``/``int``/``tuple``) returns a ``list`` of its children (backward
        compatible); a list or set of nodes returns the ``set`` union of their children. Throws an
        error if the node is not present in the graph.

        Parameters
        ----------
        nodes: hashable, or iterable of hashable
            The node (or collection of nodes) whose children would be returned.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> g = DAG(
        ...     ebunch=[
        ...         ("A", "B"),
        ...         ("C", "B"),
        ...         ("B", "D"),
        ...         ("B", "E"),
        ...         ("B", "F"),
        ...         ("E", "G"),
        ...     ]
        ... )
        >>> g.get_children("B")
        ['D', 'E', 'F']
        >>> g.get_children(["B", "E"]) == {"D", "E", "F", "G"}
        True
        """
        if isinstance(nodes, (list, set, frozenset)):
            return set().union(*(set(self.successors(n)) for n in nodes))
        return list(self.successors(nodes))

    def get_spouses(self, node: Hashable) -> set[Hashable]:
        """
        Returns the set of spouses (co-parents) of `node`.

        In a Bayesian network the spouses of a node are its children's *other* parents -- the nodes
        that share a child with `node`. This is the directed-graph counterpart of
        ``_CoreGraph.get_spouses`` (which returns bidirected-edge neighbours): a DAG has no bidirected
        edges, so the co-parent definition is the meaningful one. Throws an error if the node is not
        present in the graph.

        Parameters
        ----------
        node: string, int or any hashable python object.
            The node whose spouses (co-parents) would be returned.

        Returns
        -------
        spouses: set
            The co-parents of `node`, excluding `node` itself.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> g = DAG(ebunch=[("x", "y"), ("z", "y"), ("y", "w"), ("u", "w")])
        >>> sorted(g.get_spouses(node="x"))
        ['z']
        >>> sorted(g.get_spouses(node="y"))
        ['u']
        """
        spouses = set()
        for child in self.get_children(node):
            spouses.update(self.get_parents(child))
        spouses.discard(node)
        return spouses

    def get_independencies(self, latex=False, include_latents=False) -> Independencies | list[str]:
        """
        Computes independencies in the DAG, by checking minimal d-seperation.

        Parameters
        ----------
        latex: boolean
            If latex=True then latex string of the independence assertion
            would be created.

        include_latents: boolean
            If True, includes latent variables in the independencies. Otherwise,
            only generates independencies on observed variables.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> chain = DAG([("X", "Y"), ("Y", "Z")])
        >>> chain.get_independencies()
        (X \u27c2 Z | Y)
        """
        nodes = sorted(self.nodes())
        if not include_latents:
            nodes = [node for node in nodes if node not in self.latents]

        independencies = Independencies()
        for x, y in itertools.combinations(nodes, 2):
            if not self.has_edge(x, y) and not self.has_edge(y, x):
                minimal_separator = self.minimal_dseparator(start=x, end=y, include_latents=include_latents)
                if minimal_separator is not None:
                    independencies.add_assertions([x, y, sorted(minimal_separator)])

        independencies = independencies.reduce()

        if not latex:
            return independencies
        else:
            return independencies.latex_string()

    def local_independencies(self, variables: list[Hashable] | tuple[Hashable, ...] | str):
        """
        Returns an instance of Independencies containing the local independencies
        of each of the variables.

        Parameters
        ----------
        variables: str or array like
            variables whose local independencies are to be found.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> student = DAG()
        >>> student.add_edges_from(
        ...     [
        ...         ("diff", "grade"),
        ...         ("intel", "grade"),
        ...         ("grade", "letter"),
        ...         ("intel", "SAT"),
        ...     ]
        ... )
        >>> ind = student.local_independencies("grade")
        >>> ind
        (grade \u27c2 SAT | diff, intel)
        """

        independencies = Independencies()
        for variable in sorted(variables) if isinstance(variables, (list, tuple)) else [variables]:
            non_descendents = set(self.nodes()) - {variable} - set(nx.dfs_preorder_nodes(self, variable))
            parents = set(self.get_parents(variable))
            if non_descendents - parents:
                independencies.add_assertions([variable, sorted(non_descendents - parents), sorted(parents)])
        return independencies

    def is_iequivalent(self, model: DAG):
        """
        Checks whether the given model is I-equivalent

        Two graphs G1 and G2 are said to be I-equivalent if they have same skeleton
        and have same set of immoralities.

        Parameters
        ----------
        model : A DAG object, for which you want to check I-equivalence

        Returns
        -------
        I-equivalence: boolean
            True if both are I-equivalent, False otherwise

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> G = DAG()
        >>> G.add_edges_from([("V", "W"), ("W", "X"), ("X", "Y"), ("Z", "Y")])
        >>> G1 = DAG()
        >>> G1.add_edges_from([("W", "V"), ("X", "W"), ("X", "Y"), ("Z", "Y")])
        >>> G.is_iequivalent(G1)
        True

        """
        if not isinstance(model, DAG):
            raise TypeError(f"Model must be an instance of DAG. Got type: {type(model)}")

        if (self.to_undirected().edges() == model.to_undirected().edges()) and (
            self.get_immoralities() == model.get_immoralities()
        ):
            return True
        return False

    def get_immoralities(self) -> dict[Hashable, list[tuple[Hashable, Hashable]]]:
        """
        Finds all the immoralities in the model
        A v-structure X -> Z <- Y is an immorality if there is no direct edge between X and Y .

        Returns
        -------
        Immoralities: set
            A set of all the immoralities in the model

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> student = DAG()
        >>> student.add_edges_from(
        ...     [
        ...         ("diff", "grade"),
        ...         ("intel", "grade"),
        ...         ("intel", "SAT"),
        ...         ("grade", "letter"),
        ...     ]
        ... )
        >>> imm = student.get_immoralities()
        >>> imm["grade"]
        [('diff', 'intel')]
        """
        immoralities = dict()
        for node in self.nodes():
            parent_pairs = []
            for parents in itertools.combinations(self.predecessors(node), 2):
                if not self.has_edge(parents[0], parents[1]) and not self.has_edge(parents[1], parents[0]):
                    parent_pairs.append(tuple(sorted(parents)))
            immoralities[node] = parent_pairs
        return immoralities

    def is_dconnected(
        self,
        start: Hashable,
        end: Hashable,
        observed: Sequence[Hashable] | None = None,
        include_latents=False,
    ):
        """
        Returns True if there is an active trail (i.e. d-connection) between
        `start` and `end` node given that `observed` is observed.

        Parameters
        ----------
        start, end : int, str, any hashable python object.
            The nodes in the DAG between which to check the d-connection/active trail.

        observed : list, array-like (optional)
            If given the active trail would be computed assuming these nodes to
            be observed.

        include_latents: boolean (default: False)
            If true, latent variables are return as part of the active trail.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> student = DAG()
        >>> student.add_nodes_from(["diff", "intel", "grades", "letter", "sat"])
        >>> student.add_edges_from(
        ...     [
        ...         ("diff", "grades"),
        ...         ("intel", "grades"),
        ...         ("grades", "letter"),
        ...         ("intel", "sat"),
        ...     ]
        ... )
        >>> student.is_dconnected("diff", "intel")
        False
        >>> student.is_dconnected("grades", "sat")
        True
        """
        if end in self.active_trail_nodes(variables=start, observed=observed, include_latents=include_latents)[start]:
            return True
        else:
            return False

    def minimal_dseparator(
        self, start: Hashable, end: Hashable, include_latents=False, exclude: Iterable[Hashable] = ()
    ) -> set[Hashable] | None:
        """
        Finds the minimal d-separating set for `start` and `end`.

        Parameters
        ----------
        start: node
            The first node.

        end: node
            The second node.

        include_latents: boolean (default: False)
            If true, latent variables are consider for minimal d-seperator.

        exclude: iterable of nodes (default: ())
            Nodes that can not be part of the d-separating set.

        Returns
        -------
        set or None
            A minimal d-separating set, or None if no d-separating set exists without the excluded nodes (and the
            latent variables, unless `include_latents` is True).

        Examples
        --------
        >>> dag = DAG([("A", "B"), ("B", "C")])
        >>> dag.minimal_dseparator(start="A", end="C")
        {'B'}
        >>> dag.minimal_dseparator(start="A", end="C", exclude={"B"}) is None
        True

        References
        ----------
        - :footcite:t:`vanderzander_2019`
        - :footcite:t:`vanderzander_2020`
        """
        if (end in self.neighbors(start)) or (start in self.neighbors(end)):
            raise ValueError("No possible separators because start and end are adjacent")
        ancestors = self.get_ancestors([start, end])
        excluded = set(exclude) if include_latents else set(exclude) | set(self.latents)

        # The ancestors that are not excluded d-separate `start` and `end` whenever any set without the excluded nodes
        # does. Keep the ones reachable from `start`; if `end` is reachable too, no d-separator is possible.
        separator = ancestors - excluded - {start, end}
        reachable = self._get_moral_reachable(start, ancestors, separator)
        if end in reachable:
            return None
        separator &= reachable

        # Of these, keep the ones also reachable from `end`.
        return separator & self._get_moral_reachable(end, ancestors, separator)

    def _get_moral_reachable(
        self, start: Hashable, ancestors: set[Hashable], separator: set[Hashable]
    ) -> set[Hashable]:
        """
        Returns the nodes reachable from `start` in the moral graph of the subgraph on `ancestors`, along paths whose
        intermediate nodes are not in `separator`.

        Implements REACHABLE from van der Zander and Liśkiewicz (2020), which walks the DAG itself instead of building
        the moral graph, so that it runs in time linear in the number of edges.
        """
        # A state is a node and whether it was entered from one of its parents. A node in `separator` blocks the path,
        # except that entering it from a parent leads on to its other parents, i.e. along the moral edges between them.
        visited = {(start, False)}
        to_visit = [(start, False)]
        while to_visit:
            node, from_parent = to_visit.pop()
            if node in separator:
                next_states = [(parent, False) for parent in self.get_parents(node)] if from_parent else []
            else:
                next_states = [(parent, False) for parent in self.get_parents(node)]
                next_states += [(child, True) for child in self.get_children(node) if child in ancestors]
            for state in next_states:
                if state not in visited:
                    visited.add(state)
                    to_visit.append(state)
        return {node for node, _ in visited}

    def get_markov_blanket(self, node: Hashable) -> list[Hashable]:
        """
        Returns a markov blanket for a random variable. In the case of Bayesian Networks, the markov blanket is the set
        of node's parents, its children and its children's other parents.

        Returns
        -------
        Markov Blanket: list
            List of nodes in the markov blanket of `node`.

        Parameters
        ----------
        node: string, int or any hashable python object.
              The node whose markov blanket would be returned.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> from pgmpy.factors.discrete import TabularCPD
        >>> G = DAG(
        ...     [
        ...         ("x", "y"),
        ...         ("z", "y"),
        ...         ("y", "w"),
        ...         ("y", "v"),
        ...         ("u", "w"),
        ...         ("s", "v"),
        ...         ("w", "t"),
        ...         ("w", "m"),
        ...         ("v", "n"),
        ...         ("v", "q"),
        ...     ]
        ... )
        >>> sorted(G.get_markov_blanket("y"))
        ['s', 'u', 'v', 'w', 'x', 'z']
        """
        blanket_nodes = set(self.get_parents(node)) | set(self.get_children(node)) | self.get_spouses(node)
        return list(blanket_nodes)

    def active_trail_nodes(
        self,
        variables: list[Hashable] | Hashable,
        observed: Hashable | list[Hashable] | tuple[Hashable, Hashable] | None = None,
        include_latents=False,
    ) -> dict[Hashable, set[Hashable]]:
        """
        Returns a dictionary with the given variables as keys and all the nodes reachable
        from that respective variable as values.

        Parameters
        ----------
        variables: str or array like
            variables whose active trails are to be found.

        observed : List of nodes (optional)
            If given the active trails would be computed assuming these nodes to be
            observed.

        include_latents: boolean (default: False)
            Whether to include the latent variables in the returned active trail nodes.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> student = DAG()
        >>> student.add_nodes_from(["diff", "intel", "grades"])
        >>> student.add_edges_from([("diff", "grades"), ("intel", "grades")])
        >>> {k: sorted(v) for k, v in student.active_trail_nodes("diff").items()}
        {'diff': ['diff', 'grades']}
        >>> {k: sorted(v) for k, v in student.active_trail_nodes(["diff", "intel"], observed="grades").items()}
        {'diff': ['diff', 'intel'], 'intel': ['diff', 'intel']}

        References
        ----------
        - :footcite:t:`koller_friedman_2009` (page 75, Algorithm 3.1).
        """
        observed_list: list[Hashable] | tuple[Hashable, Hashable]
        if observed:
            if isinstance(observed, set):
                observed = list(observed)

            observed_list = observed if isinstance(observed, (list, tuple)) else [observed]
        else:
            observed_list = []
        ancestors_list = self.get_ancestors(observed_list)

        # Direction of flow of information
        # up ->  from parent to child
        # down -> from child to parent

        active_trails = {}
        for start in variables if isinstance(variables, list) else [variables]:
            visit_list = set()
            visit_list.add((start, "up"))
            traversed_list = set()
            active_nodes = set()
            while visit_list:
                node, direction = visit_list.pop()
                if (node, direction) not in traversed_list:
                    if node not in observed_list:
                        active_nodes.add(node)
                    traversed_list.add((node, direction))
                    if direction == "up" and node not in observed_list:
                        for parent in self.predecessors(node):
                            visit_list.add((parent, "up"))
                        for child in self.successors(node):
                            visit_list.add((child, "down"))
                    elif direction == "down":
                        if node not in observed_list:
                            for child in self.successors(node):
                                visit_list.add((child, "down"))
                        if node in ancestors_list:
                            for parent in self.predecessors(node):
                                visit_list.add((parent, "up"))
            if include_latents:
                active_trails[start] = active_nodes
            else:
                active_trails[start] = active_nodes - self.latents

        return active_trails

    def get_ancestors(self, nodes: str | tuple[Hashable, Hashable] | Iterable[Hashable]) -> set[Hashable]:
        """
        Returns a dictionary of all ancestors of all the observed nodes including the
        node itself.

        Parameters
        ----------
        nodes: string, list-type
            name of all the observed nodes

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> model = DAG([("D", "G"), ("I", "G"), ("G", "L"), ("I", "L")])
        >>> sorted(model.get_ancestors("G"))
        ['D', 'G', 'I']
        >>> sorted(model.get_ancestors(["G", "I"]))
        ['D', 'G', 'I']
        """
        if not isinstance(nodes, (list, tuple)):
            nodes = [nodes]

        for node in nodes:
            if node not in self.nodes():
                raise ValueError(f"Node {node} not in graph")

        ancestors_list = set()
        for node in nodes:
            ancestors_list.update(nx.ancestors(self, node))

        ancestors_list.update(nodes)
        return ancestors_list

    def get_possible_descendants(self, nodes: Hashable | Iterable[Hashable]) -> set[Hashable]:
        """
        Returns the descendants of `nodes`, including `nodes`.

        In a DAG every possible descendant is a descendant. This matches
        :meth:`pgmpy.base.PDAG.get_possible_descendants` for the other graph classes.

        Parameters
        ----------
        nodes : Hashable or iterable of Hashable
            A single node, or a list/set of nodes; descendants are unioned over the collection.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("A", "B"), ("B", "C"), ("D", "C")])
        >>> sorted(dag.get_possible_descendants("A"))
        ['A', 'B', 'C']
        """
        nodes = list(nodes) if isinstance(nodes, (list, set, frozenset)) else [nodes]
        descendants = set(nodes)
        for node in nodes:
            descendants.update(nx.descendants(G=self, source=node))
        return descendants

    def get_proper_causal_path_nodes(
        self, exposures: Iterable[Hashable], outcomes: Iterable[Hashable]
    ) -> set[Hashable]:
        """
        Returns the nodes, other than `exposures`, on proper causal paths from `exposures` to `outcomes`.

        A proper causal path is a directed path from an exposure to an outcome with no other exposure on it.

        Parameters
        ----------
        exposures : iterable of Hashable
            The exposure variables.

        outcomes : iterable of Hashable
            The outcome variables.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("X", "M"), ("M", "Y"), ("X", "W"), ("Z", "X"), ("Z", "Y")])
        >>> sorted(dag.get_proper_causal_path_nodes(exposures=["X"], outcomes=["Y"]))
        ['M', 'Y']

        References
        ----------
        - :footcite:t:`vanderzander_2019`
        """
        exposures = set(exposures)
        outcomes = set(outcomes)

        # Step 1: Find the nodes that the exposures reach without entering another exposure.
        visited = set(exposures)
        frontier = list(exposures)
        while frontier:
            node = frontier.pop()
            for child in self.successors(node):
                if child not in visited:
                    visited.add(child)
                    frontier.append(child)
        descendants = visited - exposures

        # Step 2: Find the nodes that reach the outcomes without leaving an exposure.
        visited = exposures | outcomes
        frontier = list(outcomes)
        while frontier:
            node = frontier.pop()
            for parent in self.predecessors(node):
                if parent not in visited:
                    visited.add(parent)
                    frontier.append(parent)
        ancestors = visited - exposures

        return descendants & ancestors

    def is_amenable(self, exposures: Iterable[Hashable], outcomes: Iterable[Hashable]) -> bool:
        """
        Checks if every proper causal path from `exposures` to `outcomes` starts with a visible directed edge.

        Every DAG is amenable, so this always returns True. This matches :meth:`pgmpy.base.PDAG.is_amenable` for the
        other graph classes.

        Parameters
        ----------
        exposures : iterable of Hashable
            The exposure variables.

        outcomes : iterable of Hashable
            The outcome variables.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> DAG([("X", "Y")]).is_amenable(exposures=["X"], outcomes=["Y"])
        True
        """
        return True

    def to_pdag(self):
        """
        Returns the CPDAG (Completed Partial DAG) of the DAG representing the equivalence class
        that the given DAG belongs to.

        Returns
        -------
        CPDAG: pgmpy.base.PDAG
            An instance of pgmpy.base.PDAG representing the CPDAG of the given DAG.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("A", "B"), ("B", "C"), ("C", "D")])
        >>> pdag = dag.to_pdag()
        >>> pdag.directed_edges
        set()

        References
        ----------
        - :footcite:t:`chickering_2002a` (Figures 4 and 5).
        """
        # Perform a topological sort on the nodes
        topo_order = list(nx.topological_sort(self))
        node_order = {node: i for i, node in enumerate(topo_order)}

        # Initialize edge ordering
        i = 0
        edge_order = {}
        unordered_edges = set(self.edges())

        # While there are unordered edges
        while unordered_edges:
            # Find lowest ordered node with unordered edges incident into it
            nodes_with_unordered_edges = {edge[1] for edge in unordered_edges}
            y = min(nodes_with_unordered_edges, key=lambda x: node_order[x])

            # Find highest ordered node for which x->y is not ordered
            unordered_edges_into_y = {edge for edge in unordered_edges if edge[1] == y}
            x = max(
                (edge[0] for edge in unordered_edges_into_y),
                key=lambda x: node_order[x],
            )

            # Label x->y with order i
            edge_order[(x, y)] = i
            i += 1
            unordered_edges.remove((x, y))

        # Label every edge as "unknown"
        edge_labels = dict.fromkeys(self.edges(), "unknown")

        # While there are edges labeled "unknown"
        while any(label == "unknown" for label in edge_labels.values()):
            # Let x -> y be the lowest ordered edge that is labeled "unknown"
            unknown_edges = [(edge, edge_order[edge]) for edge, label in edge_labels.items() if label == "unknown"]
            x, y = min(unknown_edges, key=lambda x: x[1])[0]

            # Check compelled parents
            compelled_parents = [w for w in self.get_parents(x) if edge_labels.get((w, x)) == "compelled"]
            for w in compelled_parents:
                if not self.has_edge(w, y):
                    # Label x -> y and every edge incident into y with "compelled"
                    edge_labels[(x, y)] = "compelled"
                    for z in self.get_parents(y):
                        if edge_labels.get((z, y)) == "unknown":
                            edge_labels[(z, y)] = "compelled"
                    break
                else:
                    # Label w -> y with "compelled"
                    edge_labels[(w, y)] = "compelled"

            # Check for v-structures
            if edge_labels.get((x, y)) != "compelled":
                v_structure_exists = False
                for z in self.get_parents(y):
                    if z != x and not self.has_edge(z, x):
                        v_structure_exists = True
                        break

                if v_structure_exists:
                    # Label x -> y and all "unknown" edges incident into y with "compelled"
                    edge_labels[(x, y)] = "compelled"
                    for z in self.get_parents(y):
                        if edge_labels.get((z, y)) == "unknown":
                            edge_labels[(z, y)] = "compelled"
                else:
                    # Label x -> y and all "unknown" edges incident into y with "reversible"
                    edge_labels[(x, y)] = "reversible"
                    for z in self.get_parents(y):
                        if edge_labels.get((z, y)) == "unknown":
                            edge_labels[(z, y)] = "reversible"

        # Create PDAG with directed and undirected edges
        directed_edges = [(*edge, "->") for edge, label in edge_labels.items() if label == "compelled"]
        undirected_edges = [(*edge, "--") for edge, label in edge_labels.items() if label == "reversible"]

        from pgmpy.base import PDAG

        pdag = PDAG()
        pdag.add_edges_from(directed_edges)
        pdag.add_edges_from(undirected_edges)
        pdag.latents = self.latents
        pdag.add_nodes_from(self.nodes())
        return pdag

    def to_admg(self) -> ADMG:
        """
        Returns the latent projection of the DAG onto its observed variables, as an ADMG.

        Every vertex of an ADMG is observed, so the latent variables of the DAG are marginalized out and their
        effects are carried by the edges between the observed variables. For observed variables ``X`` and ``Y``,
        the projection has:

        - a directed edge ``X -> Y`` if the DAG has a directed path from ``X`` to ``Y`` whose intermediate nodes
          are all latent, and
        - a bidirected edge ``X <> Y`` if some latent variable has directed paths to both ``X`` and ``Y`` whose
          intermediate nodes are all latent, i.e. ``X`` and ``Y`` share a latent common cause.

        The projection preserves the d-separation relations among the observed variables, which the ADMG represents as
        m-separation. The roles of the observed variables are kept.

        Returns
        -------
        pgmpy.base.ADMG
            The latent projection over the observed variables.

        See Also
        --------
        pgmpy.base.ADMG.to_dag : The reverse conversion, replacing each bidirected edge with a latent parent.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y")], latents={"U"})
        >>> admg = dag.to_admg()
        >>> sorted(admg.get_edges(data=True))
        [('M', 'Y', '->'), ('X', 'M', '->'), ('X', 'Y', '<>')]

        References
        ----------
        - :footcite:t:`richardson_2003`
        """
        from pgmpy.base import ADMG

        latents = self.latents
        admg = ADMG()
        admg.add_nodes_from(node for node in self.nodes() if node not in latents)
        for source in self.nodes():
            # Observed nodes reachable from `source` by a directed path whose intermediate nodes are all latent.
            reached, visited, stack = [], set(), list(self.successors(source))
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                if node in latents:
                    stack.extend(self.successors(node))
                else:
                    reached.append(node)

            if source in latents:
                for u, v in itertools.combinations(reached, 2):
                    if not admg.has_edge(u, v, "<>"):
                        admg.add_edge(u, v, "<>")
            else:
                admg.add_edges_from([(source, v, "->") for v in reached])

        # Roles on latent nodes, including the latents role itself, are dropped.
        for role, variables in self.get_role_dict().items():
            admg.with_role(role=role, variables=[node for node in variables if node not in latents], inplace=True)
        return admg

    def to_adjacency(self, encoding: str = "edge_type", nodelist: list | None = None) -> pd.DataFrame:
        """
        Return the adjacency matrix of the DAG as a ``pandas.DataFrame``.

        Temporary shim mirroring :meth:`pgmpy.base._base._CoreGraph.to_adjacency` until ``DAG`` itself
        inherits ``_CoreGraph``. Every edge of a DAG is a directed ``u -> v`` edge, so only the
        ``"edge_type"`` and ``"binary"`` (alias ``"bnlearn"``) encodings are supported.

        Parameters
        ----------
        encoding : str (default="edge_type")
            - ``"edge_type"`` : ``M.loc[u, v]`` is ``"->"`` and ``M.loc[v, u]`` is ``"<-"`` for an edge
              ``u -> v`` (else ``0``).
            - ``"binary"`` / ``"bnlearn"`` : ``M.loc[u, v] = 1`` iff ``u -> v`` (directed, asymmetric).

        nodelist : list, optional (default=None)
            Row/column ordering. If ``None``, the sorted node list is used.

        Returns
        -------
        pandas.DataFrame
        """
        nodes = sorted(self.nodes()) if nodelist is None else list(nodelist)
        if encoding in ("binary", "bnlearn"):
            return nx.to_pandas_adjacency(self, nodelist=nodes, dtype=int, weight=None)
        if encoding == "edge_type":
            adj = pd.DataFrame(0, index=nodes, columns=nodes, dtype=object)
            for u, v in self.edges():
                adj.at[u, v] = "->"
                adj.at[v, u] = "<-"
            return adj
        raise ValueError(
            f"DAG.to_adjacency is a temporary shim supporting encoding in {{'edge_type', 'binary'}}; "
            f"got {encoding!r}. Other encodings become available once DAG inherits _CoreGraph."
        )

    def do(self, nodes: Hashable | Iterable[Hashable], inplace: bool = False):
        """
        Applies the do operator to the graph and returns a new DAG with the
        transformed graph.

        The do-operator, do(X = x) has the effect of removing all edges from
        the parents of X and setting X to the given value x.

        Parameters
        ----------
        nodes : Hashable or iterable of Hashable
            The variable(s) to intervene on; all must be present in the graph. A ``str``, ``int``
            or ``tuple`` is one node; a list, set or frozenset is a collection.

        inplace: boolean (default: False)
            If inplace=True, makes the changes to the current object,
            otherwise returns a new instance.

        Returns
        -------
        Modified DAG: pgmpy.base.DAG
            The post-intervention graph: `self` if `inplace=True`, otherwise a modified copy.

        Raises
        ------
        ValueError
            If any node is not present in the graph.

        Examples
        --------
        Initialize a DAG

        >>> graph = DAG()
        >>> graph.add_edges_from([("X", "A"), ("A", "Y"), ("A", "B")])
        >>> # Applying the do-operator will return a new DAG with the desired structure.
        >>> graph_do_A = graph.do("A")
        >>> # Which we can verify is missing the edges we would expect.
        >>> sorted(graph_do_A.edges)
        [('A', 'B'), ('A', 'Y')]

        References
        ----------
        - :footcite:t:`pearl_2009` (page 70).
        """
        nodes = list(nodes) if isinstance(nodes, (list, set, frozenset)) else [nodes]
        if missing := (set(nodes) - set(self.nodes())):
            raise ValueError(f"Nodes not found in the model: {missing}")

        dag = self if inplace else self.copy()
        for node in nodes:
            for parent in list(dag.predecessors(node)):
                dag.remove_edge(parent, node)
        return dag

    def get_ancestral_graph(self, nodes: Iterable[Hashable]):
        """
        Returns the ancestral graph of the given `nodes`. The ancestral graph only
        contains the nodes which are ancestors of at least one of the variables in
        node.

        Parameters
        ----------
        node: iterable
            List of nodes whose ancestral graph needs to be computed.

        Returns
        -------
        Ancestral Graph: pgmpy.base.DAG

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("A", "C"), ("B", "C"), ("D", "A"), ("D", "B")])
        >>> anc_dag = dag.get_ancestral_graph(nodes=["A", "B"])
        >>> anc_dag.edges()
        OutEdgeView([('D', 'A'), ('D', 'B')])
        """
        return self.subgraph(nodes=self.get_ancestors(nodes=nodes))

    def to_daft(
        self,
        node_pos: str | dict[Hashable, tuple[int, int]] = "circular",
        latex=True,
        pgm_params={},
        edge_params={},
        node_params={},
        plot_edge_strength=False,
    ):
        """
        Returns a daft (https://docs.daft-pgm.org/en/latest/) object which can be rendered for
        publication quality plots. The returned object's render method can be called to see the plots.

        Parameters
        ----------
        node_pos: str or dict (default: circular)
            If str: Must be one of the following: circular, kamada_kawai, planar, random, shell, sprint,
                spectral, spiral. Please refer:
                  https://networkx.org/documentation/stable//reference/drawing.html#module-networkx.drawing.layout
                    for details on these layouts.

            If dict should be of the form {node: (x coordinate, y coordinate)} describing the x and y coordinate of each
            node.

            If no argument is provided uses circular layout.

        latex: boolean
            Whether to use latex for rendering the node names.

        pgm_params: dict (optional)
            Any additional parameters that need to be passed to `daft.PGM` initializer.
            Should be of the form: {param_name: param_value}

        edge_params: dict (optional)
            Any additional edge parameters that need to be passed to `daft.add_edge` method.
            Should be of the form: {(u1, v1): {param_name: param_value}, (u2, v2): {...} }

        node_params: dict (optional)
            Any additional node parameters that need to be passed to `daft.add_node` method.
            Should be of the form: {node1: {param_name: param_value}, node2: {...} }

        plot_edge_strength: bool (default: False)
            If True, displays edge strength values as labels on edges.
            Requires edge strengths to be computed first using the edge_strength() method.

        Returns
        -------
        Daft object: daft.PGM object
            Daft object for plotting the DAG.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("a", "b"), ("b", "c"), ("d", "c")])
        >>> dag.to_daft(
        ...     node_pos={"a": (0, 0), "b": (1, 0), "c": (2, 0), "d": (1, 1)}
        ... )  # doctest: +SKIP
        <daft.PGM at ...>
        >>> dag.to_daft(node_pos="circular")  # doctest: +SKIP
        <daft.PGM at ...>
        >>> dag.to_daft(
        ...     node_pos="circular", pgm_params={"observed_style": "inner"}
        ... )  # doctest: +SKIP
        <daft.PGM at ...>
        >>> dag.to_daft(
        ...     node_pos="circular",
        ...     edge_params={("a", "b"): {"label": 2}},
        ...     node_params={"a": {"shape": "rectangle"}},
        ...     )  # doctest: +SKIP
        <daft.PGM at ...>
        """
        try:
            from daft import PGM
        except ImportError as e:
            raise ImportError(
                f"{e}. Package `daft` is required for plotting probabilistic graphical models.\n"
                "Please install it using: pip install daft-pgm\n"
                "Documentation: https://docs.daft-pgm.org/en/latest/"
            ) from None

        # Check edge strength existence if plotting is requested
        if plot_edge_strength:
            missing_strengths = []
            for u, v in self.edges():
                if "strength" not in self.edges[(u, v)]:
                    missing_strengths.append((u, v))

            if missing_strengths:
                raise ValueError(
                    f"Edge strength plotting requested but strengths not found for edges: {missing_strengths}. "
                    "Use edge_strength() method to compute strengths first."
                )

        if isinstance(node_pos, str):
            supported_layouts = {
                "circular": nx.circular_layout,
                "kamada_kawai": nx.kamada_kawai_layout,
                "planar": nx.planar_layout,
                "random": nx.random_layout,
                "shell": nx.shell_layout,
                "spring": nx.spring_layout,
                "spectral": nx.spectral_layout,
                "spiral": nx.spiral_layout,
            }
            if node_pos not in supported_layouts:
                raise ValueError("Unknown node_pos argument. Please refer docstring for accepted values")
            else:
                node_pos = supported_layouts[node_pos](self)
        elif isinstance(node_pos, dict):
            for node in self.nodes():
                if node not in node_pos:
                    raise ValueError(f"No position specified for {node}.")
        else:
            raise ValueError("Argument node_pos not valid. Please refer to the docstring.")

        daft_pgm = PGM(**pgm_params)
        for node in self.nodes():
            observed = node in self.observed
            extra_params = node_params.get(node, dict())

            if latex:
                daft_pgm.add_node(
                    node,
                    rf"${node}$",
                    node_pos[node][0],
                    node_pos[node][1],
                    observed=observed,
                    **extra_params,
                )
            else:
                daft_pgm.add_node(
                    node,
                    f"{node}",
                    node_pos[node][0],
                    node_pos[node][1],
                    observed=observed,
                    **extra_params,
                )

        for u, v in self.edges():
            try:
                extra_params = edge_params[(u, v)]
            except KeyError:
                extra_params = dict()

            # Add edge strength as label if requested
            if plot_edge_strength:
                strength_value = self.edges[(u, v)]["strength"]
                strength_label = f"{strength_value: .3f}"
                if "label" not in extra_params:
                    extra_params["label"] = strength_label

            daft_pgm.add_edge(u, v, **extra_params)

        return daft_pgm

    @staticmethod
    @_rename_to_rng("seed")
    def get_random(
        n_nodes=5,
        n_edges: int | None = None,
        edge_prob: float | None = None,
        node_names: list[Hashable] | None = None,
        latents=False,
        rng: int | np.random.Generator | None = None,
    ) -> DAG:
        """
        Returns a randomly generated DAG with `n_nodes` number of nodes.

        If `n_edges` is specified, generates a DAG with exactly that many edges.
        If `n_edges` is None, edges are added randomly with probability `edge_prob`.
        If both `n_edges` and `edge_prob` are None, uses default `edge_prob=0.5`.

        Parameters
        ----------
        n_nodes: int
            The number of nodes in the randomly generated DAG.

        n_edges: int or None (default: None)
            The number of edges in the randomly generated DAG.

        edge_prob: float or None
            The probability of edge between any two nodes in the topologically
            sorted DAG.

        node_names: list (default: None)
            A list of variables names to use in the random graph.
            If None, the node names are "X_0", "X_1", ..., "X_{n-1}".

        latents: bool (default: False)
            If True, includes latent variables in the generated DAG.

        rng: int, numpy.random.Generator or None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0.

        Returns
        -------
        Random DAG: pgmpy.base.DAG
            The randomly generated DAG.

        Raises
        ------
        ValueError
            If `len(node_names) != n_nodes`.
            If `n_edges` is outside `[0, n_nodes * (n_nodes - 1) // 2]`.
            If both `n_edges` and `edge_prob` are specified.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> random_dag = DAG.get_random(n_nodes=10, edge_prob=0.3, rng=42)
        >>> sorted(random_dag.nodes())
        ['X_0', 'X_1', 'X_2', 'X_3', 'X_4', 'X_5', 'X_6', 'X_7', 'X_8', 'X_9']
        >>> sorted(random_dag.edges())  # doctest: +NORMALIZE_WHITESPACE
        [('X_0', 'X_2'), ('X_0', 'X_3'), ('X_2', 'X_9'), ('X_3', 'X_1'),
         ('X_3', 'X_4'), ('X_3', 'X_8'), ('X_5', 'X_2'), ('X_5', 'X_6'),
         ('X_5', 'X_9'), ('X_6', 'X_0'), ('X_6', 'X_1'), ('X_6', 'X_3'),
         ('X_6', 'X_4'), ('X_6', 'X_9'), ('X_7', 'X_1'), ('X_7', 'X_2'),
         ('X_7', 'X_4'), ('X_7', 'X_8')]

        >>> dag = DAG.get_random(n_nodes=5, n_edges=6, rng=42)
        >>> dag.number_of_edges()
        6
        """
        gen = np.random.default_rng(rng)

        if node_names is None:
            node_names = [f"X_{i}" for i in range(n_nodes)]

        if len(node_names) != n_nodes:
            raise ValueError(f"Length of node_names ({len(node_names)}) must be equal to n_nodes ({n_nodes}).")

        if n_edges is not None and edge_prob is not None:
            raise ValueError("Only one of n_edges or edge_prob can be specified.")

        if n_edges is None and edge_prob is None:
            edge_prob = 0.5
            logger.debug("Using default edge_prob=0.5 since neither n_edges nor edge_prob were specified.")

        shuffled_names = list(node_names)
        gen.shuffle(shuffled_names)
        if n_edges is not None:
            max_edges = n_nodes * (n_nodes - 1) // 2
            if n_edges < 0 or n_edges > max_edges:
                raise ValueError(f"Invalid n_edges={n_edges}. For n_nodes={n_nodes}, valid range is [0, {max_edges}].")
            # Apply a random node permutation to avoid label-order bias
            perm = gen.permutation(n_nodes)
            upper_i, upper_j = np.triu_indices(n_nodes, k=1)
            chosen = gen.choice(len(upper_i), size=n_edges, replace=False)

            adj_mat = np.zeros((n_nodes, n_nodes), dtype=int)
            adj_mat[perm[upper_i[chosen]], perm[upper_j[chosen]]] = 1
            adj_pd = pd.DataFrame(adj_mat, columns=shuffled_names, index=shuffled_names)

        else:
            # Step 1: Generate a matrix of 0 and 1. Prob of choosing 1 = edge_prob
            adj_mat = gen.choice([0, 1], size=(n_nodes, n_nodes), p=[1 - edge_prob, edge_prob])
            # Step 2: Use the upper triangular part of the matrix as adjacency.
            adj_pd = pd.DataFrame(np.triu(adj_mat, k=1), columns=shuffled_names, index=shuffled_names)

        nx_dag = nx.from_pandas_adjacency(adj_pd, create_using=nx.DiGraph)
        dag = DAG(nx_dag)

        dag.add_nodes_from(node_names)

        if latents:
            dag.latents = set(gen.choice(dag.nodes(), gen.integers(low=0, high=len(dag.nodes()))))
        return dag

    def to_graphviz(self, plot_edge_strength=False):
        """
        Retuns a pygraphviz object for the DAG. pygraphviz is useful for
        visualizing the network structure.

        Parameters
        ----------
        plot_edge_strength: bool (default: False)
            If True, displays edge strength values as labels on edges.
            Requires edge strengths to be computed first using the edge_strength() method.

        Returns
        -------
        AGraph object: pygraphviz.AGraph
            pygraphviz object for plotting the DAG.

        Examples
        --------
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/alarm")
        >>> model.to_graphviz()  # doctest: +ELLIPSIS
        <AGraph b'unknown' <Swig Object of type 'Agraph_t *' at 0x...>
        """
        if plot_edge_strength:
            missing_strengths = []
            for u, v in self.edges():
                if "strength" not in self.edges[(u, v)]:
                    missing_strengths.append((u, v))

            if missing_strengths:
                raise ValueError(
                    f"Edge strength plotting requested but strengths not found for edges: {missing_strengths}. "
                    "Use edge_strength() method to compute strengths first."
                )

        agraph = nx.nx_agraph.to_agraph(self)

        if plot_edge_strength:
            for u, v in self.edges():
                strength_value = self.edges[(u, v)]["strength"]
                strength_label = f"{strength_value: .3f}"
                agraph.get_edge(u, v).attr["label"] = strength_label

        return agraph

    def to_lavaan(self) -> str:
        """
        Convert the DAG to lavaan syntax representation.

        The lavaan syntax represents structural equations where each line
        shows a dependent variable regressed on its parents using the ~ operator.
        Isolated nodes (nodes with no parents) are not included in the output.

        Returns
        -------
        str
            String representation of the DAG in lavaan syntax format.
            Each line represents a regression equation where the dependent
            variable is regressed on its parents.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("X", "Y"), ("Z", "Y")])
        >>> print(dag.to_lavaan())
        Y ~ X + Z

        >>> dag2 = DAG([("A", "B"), ("B", "C")])
        >>> print(dag2.to_lavaan())
        B ~ A
        C ~ B

        >>> # Empty DAG returns empty string
        >>> empty_dag = DAG()
        >>> empty_dag.to_lavaan()
        ''

        Notes
        -----
        - Node names are converted to string representations using str().
        - If node names contain spaces or special characters, they will be used as-is.
        - Users should ensure node names are valid in R/lavaan context if needed.

        References
        ----------
        lavaan syntax: http://lavaan.ugent.be/tutorial/syntax1.html
        """
        lavaan_statements = []

        # Create regression equations for nodes with parents in the format "Y ~ X + Z"
        for node in sorted(self.nodes(), key=str):
            parents = self.get_parents(node)
            if parents:
                node_str = str(node)
                parent_strs = sorted([str(parent) for parent in parents], key=str)
                parents_str = " + ".join(parent_strs)
                lavaan_statements.append(f"{node_str} ~ {parents_str}")

        return "\n".join(lavaan_statements)

    def to_dagitty(self) -> str:
        """
        Convert the DAG to dagitty syntax representation.

        The dagitty syntax represents directed acyclic graphs using
        the dag { statements } format with -> for directed edges.
        Isolated nodes (nodes with no edges) are included as standalone nodes.

        Returns
        -------
        str
            String representation of the DAG in dagitty syntax format.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> dag = DAG([("X", "Y"), ("Z", "Y")])
        >>> print(dag.to_dagitty())
        dag {
        X -> Y
        Z -> Y
        }

        >>> dag2 = DAG([("A", "B"), ("B", "C")])
        >>> print(dag2.to_dagitty())
        dag {
        A -> B
        B -> C
        }

        >>> # DAG with isolated node
        >>> dag3 = DAG()
        >>> dag3.add_nodes_from(["A", "B"])
        >>> dag3.add_edge("A", "B")
        >>> dag3.add_node("C")  # Isolated node
        >>> print(dag3.to_dagitty())
        dag {
        A -> B
        C
        }

        Notes
        -----
        - Node names are converted to string representations using str().
        - If node names contain spaces or special characters, they will be used as-is.
        - Users should ensure node names are valid in R/dagitty context if needed.

        References
        ----------
        dagitty syntax: https://cran.r-project.org/web/packages/dagitty/dagitty.pdf
        """
        statements = []

        # Create edge statements in "X -> Y" format and add isolated nodes
        if self.edges():
            edge_statements = []
            for parent, child in sorted(self.edges(), key=lambda x: (str(x[0]), str(x[1]))):
                parent_str = str(parent)
                child_str = str(child)
                edge_statements.append(f"{parent_str} -> {child_str}")
            statements.extend(edge_statements)

        for node in sorted(nx.isolates(self), key=str):
            statements.append(str(node))

        content = "\n".join(statements)
        if content:
            return f"dag {{\n{content}\n}}"
        else:
            return "dag {\n}"

    def _variable_name_contains_non_string(self):
        """
        Checks if the variable names contain any non-string values. Used only for CausalInference class.
        """
        for node in list(self.nodes()):
            if not isinstance(node, str):
                return (node, type(node))
        return False

    def copy(self):
        """Returns a copy of the DAG object."""
        # Edges are added after construction to skip the constructor's cycle check, which a copy of a DAG always passes.
        dag = DAG()
        dag.add_edges_from(self.edges())
        dag.add_nodes_from(self.nodes())

        for role, vars in self.get_role_dict().items():
            dag.with_role(role=role, variables=vars, inplace=True)

        return dag

    def __eq__(self, other):
        """
        Checks if two DAGs are equal. Two DAGs are considered equal if they
        have the same nodes, edges, latent variables, and variable roles.

        Parameters
        ----------
        other: DAG object
            The other DAG to compare with.

        Returns
        -------
        bool
            True if the DAGs are equal, False otherwise.
        """
        if not isinstance(other, DAG):
            return False

        return (
            set(self.nodes()) == set(other.nodes())
            and set(self.edges()) == set(other.edges())
            and self.latents == other.latents
            and self.get_role_dict() == other.get_role_dict()
        )

    def edge_strength(
        self,
        data: pd.DataFrame,
        edges: tuple[Hashable, Hashable] | list[tuple[Hashable, Hashable]] | None = None,
        ci_test: str | BaseCITest | None = None,
    ) -> dict[tuple[Hashable, Hashable], float | None]:
        """
        Computes the strength of each edge in `edges`. The strength is bounded
        between 0 and 1, with 1 signifying strong effect.

        The edge strength is defined as the effect size measure of a
        Conditional Independence test using the parents as the conditional set.
        The strength quantifies the effect of edge[0] on edge[1] after
        controlling for any other influence paths. We use a residualization-based
        CI test[1] to compute the strengths.

        Interpretation:
        - The strength is the Pillai's Trace effect size of partial correlation.
        - Measures the strength of linear relationship between the residuals.
        - Works for any mixture of categorical and continuous variables.
        - The value is bounded between 0 and 1:
        - Strength close to 1 → strong dependence.
        - Strength close to 0 → conditional independence.

        Parameters
        ----------
        data : pandas.DataFrame
            Dataset to compute edge strengths on.

        edges : tuple, list, or None (default: None)
            - None: Compute for all DAG edges.
            - Tuple (X, Y): Compute for edge X → Y.
            - List of tuples: Compute for selected edges.

        ci_test : str or instance of BaseCITest
            The conditional independence test whose effect size to use as edge strength

        Returns
        -------
        dict
            Dictionary mapping edges to their strength values.

        Warns
        -----
        UserWarning
            If requested edges are skipped because an endpoint or a parent of
            the target is latent. Only strengths for the remaining requested
            edges are returned.

        Examples
        --------
        >>> from pgmpy.models import LinearGaussianBayesianNetwork as LGBN
        >>> from pgmpy.factors.continuous import LinearGaussianCPD
        >>> # Create a linear Gaussian Bayesian network
        >>> linear_model = LGBN([("X", "Y"), ("Z", "Y")])
        >>> # Create CPDs with specific beta values
        >>> x_cpd = LinearGaussianCPD(variable="X", beta=[0], std=1)
        >>> y_cpd = LinearGaussianCPD(
        ...     variable="Y", beta=[0, 0.4, 0.6], std=1, evidence=["X", "Z"]
        ... )
        >>> z_cpd = LinearGaussianCPD(variable="Z", beta=[0], std=1)
        >>> # Add CPDs to the model
        >>> linear_model.add_cpds(x_cpd, y_cpd, z_cpd)
        >>> # Simulate data from the model
        >>> data = linear_model.simulate(n_samples=int(1e4), rng=42)
        >>> # Create DAG and compute edge strengths
        >>> dag = DAG([("X", "Y"), ("Z", "Y")])
        >>> strengths = dag.edge_strength(data)  # doctest: +SKIP
        >>> sorted(strengths.items())  # doctest: +SKIP
        [(('X', 'Y'), 0.4...), (('Z', 'Y'), 0.6...)]
        >>> strengths[("X", "Y")]  # doctest: +SKIP
        np.float64(0.1454172599124535)
        >>> strengths[("Z", "Y")]  # doctest: +SKIP
        np.float64(0.26003467856256834)

        References
        ----------
        - :footcite:t:`ankan_textor_2023`
        """

        # If edges is None, compute for all edges in the DAG
        if edges is None:
            edges_to_compute = list(self.edges())
        # If edges is a single edge tuple
        elif isinstance(edges, tuple) and len(edges) == 2:
            edges_to_compute = [edges]
        # If edges is a list of edge tuples
        elif isinstance(edges, list) and all(isinstance(edge, tuple) and len(edge) == 2 for edge in edges):
            edges_to_compute = edges
        else:
            raise ValueError(
                "edges parameter must be either None, a 2-tuple (X, Y), or a list of 2-tuples [(X1, Y1), (X2, Y2), ...]"
            )

        ci_test = get_ci_test(test=ci_test, data=data)

        strengths = {}
        skipped_edges = []

        for edge in edges_to_compute:
            x, y = edge

            # Get parents of x and y using get_parents instead of predecessors
            pa_Y = self.get_parents(y)

            # Check if either x or y is a latent node
            if x in self.latents or y in self.latents or any(parent in self.latents for parent in pa_Y):
                skipped_edges.append(edge)
                continue

            # Combine parents for conditioning set (excluding x and y themselves)
            conditioning_set = set(pa_Y) - {x, y}

            # Run CI test and get effect size
            ci_test.run_test(X=x, Y=y, Z=tuple(conditioning_set))

            # Store the edge strength
            strengths[edge] = ci_test.effect_size_

            # store the values in the graph as well
            self.edges[edge]["strength"] = ci_test.effect_size_

        if skipped_edges:
            _warn_external(
                "Skipped computing strengths for edges with a latent endpoint "
                f"or a latent parent of the target: {skipped_edges}. "
                "Returning strengths only for the remaining requested edges.",
                UserWarning,
            )

        return strengths

    def __hash__(self):
        """
        Returns a hash value for the DAG object. The hash value is computed based on
        the nodes, edges, latent variables, and variable roles of the DAG.
        """
        return hash(
            (
                frozenset(self.nodes()),
                frozenset(self.edges()),
                frozenset(self.latents),
                frozenset((role, frozenset(self.get_role(role))) for role in self.get_roles()),
            )
        )

    def get_stats(self):
        """
        Returns a dictionary of summary statistics about the structure of the DAG.

        Returns
        -------
        dict
            Dictionary containing summary statistics of the DAG.

        n_nodes : int
            Number of nodes in the DAG.
        n_edges : int
            Number of edges in the DAG.
        n_root_nodes : int
            Number of nodes with no parents.
        n_leaf_nodes : int
            Number of nodes with no children.
        edge_density : float
            Ratio of edges to maximum possible edges.
        n_connected_components : int
            Number of weakly connected components.
        n_v_structures : int
            Number of v-structures (immoralities).
        avg_n_parents : float
            Average number of parents per node.
        max_n_parents : int
            Maximum number of parents of any node.
        n_latent_nodes : int
            Number of latent (unobserved) nodes in the DAG.

        Causal statistics : only computed if exposures and outcomes are provided.
        n_exposures : int
            Number of exposure nodes.
        n_outcomes : int
            Number of outcome nodes.
        n_causal_paths : int
            Number of directed paths from exposures to outcomes.
        n_direct_paths : int
            Number of causal paths with no mediator.
        n_mediated_paths : int
            Number of causal paths through at least one mediator.
        n_mediators : int
            Number of nodes mediating at least one exposure-outcome path.
        n_confounding_paths : int
            Number of backdoor paths from exposures to outcomes.

        Examples
        --------
        >>> from pgmpy.base import DAG
        >>> from pprint import pprint
        >>> dag = DAG([('D', 'G'), ('I', 'G'), ('G', 'L'), ('I', 'S')])
        >>> pprint(dag.get_stats())
        {'avg_n_parents': 0.8,
         'edge_density': 0.4,
         'max_n_parents': 2,
         'n_connected_components': 1,
         'n_edges': 4,
         'n_latent_nodes': 0,
         'n_leaf_nodes': 2,
         'n_nodes': 5,
         'n_root_nodes': 2,
         'n_v_structures': 1}
        >>> dag2 = DAG(
        ...     ebunch=[('D', 'G'), ('I', 'G'), ('G', 'L'), ('I', 'S')],
        ...     roles={'exposures': 'D', 'outcomes': 'L'}
        ... )
        >>> pprint(dag2.get_stats())
        {'avg_n_parents': 0.8,
         'edge_density': 0.4,
         'max_n_parents': 2,
         'n_causal_paths': 1,
         'n_confounding_paths': 0,
         'n_connected_components': 1,
         'n_direct_paths': 0,
         'n_edges': 4,
         'n_exposures': 1,
         'n_latent_nodes': 0,
         'n_leaf_nodes': 2,
         'n_mediated_paths': 1,
         'n_mediators': 1,
         'n_nodes': 5,
         'n_outcomes': 1,
         'n_root_nodes': 2,
         'n_v_structures': 1}
        """
        no_of_nodes = self.number_of_nodes()
        no_of_edges = self.number_of_edges()

        in_degrees = dict(self.in_degree())
        out_degrees = dict(self.out_degree())

        n_v_structures = sum(len(pairs) for pairs in self.get_immoralities().values())

        stats = {
            "n_nodes": no_of_nodes,
            "n_edges": no_of_edges,
            "n_root_nodes": sum(d == 0 for d in in_degrees.values()),
            "n_leaf_nodes": sum(d == 0 for d in out_degrees.values()),
            "edge_density": ((no_of_edges) / (no_of_nodes * (no_of_nodes - 1) / 2) if no_of_nodes > 1 else 0),
            "n_connected_components": nx.number_weakly_connected_components(self),
            "n_v_structures": n_v_structures,
            "avg_n_parents": no_of_edges / no_of_nodes if no_of_nodes else 0,
            "max_n_parents": max(in_degrees.values()) if in_degrees else 0,
            "n_latent_nodes": len(getattr(self, "latents", [])),
        }

        exposures = self.get_role("exposures")
        outcomes = self.get_role("outcomes")

        if len(exposures) > 0 and len(outcomes) > 0:
            exposures = set(exposures)
            outcomes = set(outcomes)
            # Used for calculation of n_causal_paths and n_compounding_paths
            topo_order = list(nx.topological_sort(self))

            # n_causal_paths
            paths_fwd = dict.fromkeys(self.nodes(), 0)
            for exp in exposures:
                paths_fwd[exp] = 1

            for node in topo_order:
                for child in self.successors(node):
                    paths_fwd[child] += paths_fwd[node]

            n_causal_paths = sum(paths_fwd[out] for out in outcomes)

            # n_direct_paths
            n_direct_paths = sum(self.has_edge(exp, out) for exp in exposures for out in outcomes)

            # n_mediated_paths
            n_mediated_paths = n_causal_paths - n_direct_paths

            # n_mediators
            reachable_from_exp = set()
            for exp in exposures:
                reachable_from_exp |= nx.descendants(self, exp)

            can_reach_outcome = set()
            for out in outcomes:
                can_reach_outcome |= nx.ancestors(self, out)

            mediator_nodes = (reachable_from_exp & can_reach_outcome) - exposures - outcomes
            n_mediators = len(mediator_nodes)

            # n_confounding_paths
            relevant_nodes = set(self.nodes()) - exposures
            blocked_graph = self.subgraph(relevant_nodes)

            n_confounding_paths = 0

            for exp in exposures:
                for parent in self.predecessors(exp):
                    paths_conf = dict.fromkeys(blocked_graph.nodes(), 0)
                    if parent in paths_conf:
                        paths_conf[parent] = 1
                    for node in topo_order:
                        if node not in blocked_graph:
                            continue
                        for child in blocked_graph.successors(node):
                            paths_conf[child] += paths_conf[node]

                    n_confounding_paths += sum(paths_conf[out] for out in outcomes if out in paths_conf)

            stats.update(
                {
                    "n_exposures": len(exposures),
                    "n_outcomes": len(outcomes),
                    "n_causal_paths": n_causal_paths,
                    "n_direct_paths": n_direct_paths,
                    "n_mediated_paths": n_mediated_paths,
                    "n_mediators": n_mediators,
                    "n_confounding_paths": n_confounding_paths,
                }
            )

        return stats
