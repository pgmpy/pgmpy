import re

import networkx as nx
import numpy as np
from pyparsing import Forward, Group, Optional, QuotedString, Regex, Suppress, Word, ZeroOrMore, alphanums

from pgmpy.base import DAG
from pgmpy.factors.continuous import LinearGaussianCPD
from pgmpy.models import LinearGaussianBayesianNetwork
from pgmpy.readwrite._base import BaseReader, BaseWriter


class DagittyReader(BaseReader):
    """
    Reads a DAG in dagitty syntax.

    Returns a ``DAG``, or a ``LinearGaussianBayesianNetwork`` if the edges have ``beta`` coefficients. A ``<->`` edge
    becomes a latent common cause ``u_<a>_<b>`` of its two nodes. For the syntax, see
    https://www.dagitty.net/manual-3.x.pdf#page=3 and https://github.com/jtextor/dagitty/blob/7a657776dc8f5e5ba4e323edb028e2c2aaf29327/gui/js/dagitty.js#L3417

    Parameters
    ----------
    path : str or os.PathLike
        Path of the file.

    string : str
        The DAG in dagitty syntax.

    Examples
    --------
    ``DagittyReader`` is used by the ``load`` method of ``DAG``, which also accepts a file-like object.

    >>> import io
    >>> from pgmpy.base import DAG
    >>> dag = DAG.load(io.StringIO("dag { X [exposure]; Y [outcome]; U [latent]; U -> X; U -> Y; X -> Y }"))
    >>> sorted(dag.edges())
    [('U', 'X'), ('U', 'Y'), ('X', 'Y')]
    >>> dag.latents
    {'U'}
    >>> lgbn = DAG.load(io.StringIO("dag { X -> Y [beta=0.3] Y -> Z [beta=0.1] }"))
    >>> type(lgbn).__name__
    'LinearGaussianBayesianNetwork'
    """

    _tags = {"name": "dagitty"}

    def __init__(self, path=None, string=None):
        super().__init__(path=path, string=string)
        if path is not None:
            with open(path, encoding="utf-8") as f:
                self.text = f.read()
        else:
            self.text = string

    def read(self) -> DAG:
        """
        Returns the DAG read from the file/string.
        """
        # Step 1: Strip the optional graph type header, with an optional graph name, and the braces around the
        #         statements. Without a header, the text is a list of statements of a DAG.
        text = self.text
        header_match = re.match(
            r"\s*(dag|mag|pag|pdag)(?:\s+\w+)?\s*\{(.*)\}\s*$", text, flags=re.IGNORECASE | re.DOTALL
        )
        if header_match is not None:
            graph_type = header_match.group(1).lower()
            if graph_type in ("mag", "pag"):
                raise ValueError(f"dagitty {graph_type} graphs are not supported. DagittyReader reads dag graphs.")
            text = header_match.group(2)

        # Step 2: Define the grammar. A statement is a graph attribute, such as bb="0,0,1,1", or a chain of operands
        #         joined by edges, such as a -> {b c} <- d, with optional options at its end, such as [beta=0.5]. An
        #         operand is a node or a group of statements in braces. Whitespace, ";" or "," separate statements.
        quoted = QuotedString('"', esc_quote='\\"', convert_whitespace_escapes=False) | QuotedString(
            "'", esc_quote="\\'", convert_whitespace_escapes=False
        )
        name = Word(alphanums + "_.") | quoted
        option = Group(Word(alphanums + "_.") + Optional(Suppress("=") + (quoted | Regex(r"[^,\]\s]+"))))
        options = Group(Suppress("[") + ZeroOrMore(option + Optional(Suppress(","))) + Suppress("]"))
        graph_attribute = Suppress(Word(alphanums + "_.") + "=" + (quoted | Regex(r"[^;,\s}]+")))
        statement = Forward()
        statements = ZeroOrMore(statement + Optional(Suppress(";") | Suppress(",")))
        operand = name | Group(Suppress("{") + statements + Suppress("}"))
        chain = operand + ZeroOrMore(Word("<>@-") + operand)
        statement <<= graph_attribute | Group(Group(chain)("chain") + Optional(options("options")))

        # Step 3: Read the statements. A chain adds an edge between every pair of nodes across each of its edges, and
        #         its beta option is the coefficient of all these edges. A statement without edges declares its nodes,
        #         and its options give their roles, e.g. X [latent, pos="0,1"]. Each statement returns the nodes it
        #         names, so that an edge to a group connects every node in the group.
        nodes = {}
        edges = []
        bidirected_pairs = {}
        betas = {}
        roles = {"outcomes": [], "exposures": [], "latents": []}
        role_options = {
            "exposure": "exposures",
            "e": "exposures",
            "outcome": "outcomes",
            "o": "outcomes",
            "latent": "latents",
            "l": "latents",
            "unobserved": "latents",
            "u": "latents",
        }

        def read_statements(parsed_statements):
            named_nodes = []
            for parsed in parsed_statements:
                operands = []
                for operand in parsed["chain"][0::2]:
                    if isinstance(operand, str):
                        nodes[operand] = None
                        operands.append([operand])
                    else:
                        operands.append(read_statements(operand))
                    named_nodes.extend(operands[-1])
                edge_types = parsed["chain"][1::2]

                beta = None
                for option in parsed.get("options", []):
                    if option[0] == "beta":
                        beta = float(option[1])
                    elif not edge_types and option[0] in role_options:
                        roles[role_options[option[0]]].extend(operands[0])

                for index, edge_type in enumerate(edge_types):
                    if edge_type not in ("->", "<-", "<->"):
                        raise ValueError(f"Edge type '{edge_type}' is not supported in a DAG. Use '->', '<-' or '<->'.")
                    for left in operands[index]:
                        for right in operands[index + 1]:
                            if edge_type == "<->":
                                bidirected_pairs[tuple(sorted((left, right)))] = None
                            else:
                                parent, child = (left, right) if edge_type == "->" else (right, left)
                                edges.append((parent, child))
                                if beta is not None:
                                    betas[(parent, child)] = beta
            return named_nodes

        read_statements(statements.parse_string(text, parse_all=True))

        # Step 4: Add a latent common cause for each bidirected pair, named u_<a>_<b>, with a numeric suffix if the
        #         name is taken.
        for left, right in bidirected_pairs:
            latent = f"u_{left}_{right}"
            suffix = 2
            while latent in nodes:
                latent = f"u_{left}_{right}_{suffix}"
                suffix += 1
            nodes[latent] = None
            roles["latents"].append(latent)
            edges.append((latent, left))
            edges.append((latent, right))

        # Step 5: Build the graph, or a LinearGaussianBayesianNetwork if the edges have beta coefficients, and set the
        #         roles once all the nodes exist.
        model_class = LinearGaussianBayesianNetwork if betas else DAG
        model = model_class(ebunch=edges)
        model.add_nodes_from(nodes)
        for role, variables in roles.items():
            model.with_role(role=role, variables=variables, inplace=True)
        if not betas:
            return model

        # Step 6: Give each node a CPD with intercept 0 and standard deviation 1, using the beta coefficient of each
        #         edge into it, or a random coefficient for an edge without one.
        rng = np.random.default_rng()
        for node in model.nodes():
            parents = model.get_parents(node)
            beta = [0]
            for parent in parents:
                if (parent, node) in betas:
                    beta.append(betas[(parent, node)])
                else:
                    beta.append(rng.normal())
            model.add_cpds(LinearGaussianCPD(variable=node, beta=beta, std=1, evidence=parents))
        return model


class DagittyWriter(BaseWriter):
    """
    Writes a DAG in dagitty syntax.

    Writes the edges, the isolated nodes and the exposure, outcome and latent roles. Node names are written with
    ``str``, in double quotes if they have characters other than letters, digits, ``_`` and ``.``. The parameters of a
    model, such as the CPDs of a Bayesian network, are not written.

    Parameters
    ----------
    model : pgmpy.base.DAG
        The DAG to write.

    Examples
    --------
    >>> from pgmpy.base import DAG
    >>> from pgmpy.readwrite import DagittyWriter
    >>> dag = DAG([("U", "X"), ("U", "Y"), ("X", "Y")], latents={"U"}, exposures={"X"}, outcomes={"Y"})
    >>> dag.add_node("Z")
    >>> print(DagittyWriter(dag))
    dag {
    X [exposure]
    Y [outcome]
    U [latent]
    U -> X
    U -> Y
    X -> Y
    Z
    }

    References
    ----------
    dagitty syntax: https://cran.r-project.org/web/packages/dagitty/dagitty.pdf
    """

    _tags = {
        "name": "dagitty",
        "supported_graph_types": [DAG],
        "capability:parameters": False,
        "default_for": DAG,
    }

    def __str__(self) -> str:
        # Step 1: Name each node, quoting the names that dagitty can't read unquoted.
        names = {}
        for node in self.model.nodes():
            name = str(node)
            if re.fullmatch(r"[0-9A-Za-z_.]+", name) is None:
                name = '"' + name.replace('"', '\\"') + '"'
            names[node] = name

        # Step 2: Declare the exposures, outcomes and latents.
        statements = []
        declared_nodes = set()
        for role, option in (("exposures", "exposure"), ("outcomes", "outcome"), ("latents", "latent")):
            for node in sorted(self.model.get_role(role), key=str):
                statements.append(f"{names[node]} [{option}]")
                declared_nodes.add(node)

        # Step 3: Create edge statements in "X -> Y" format and add the isolated nodes that are not declared yet.
        for parent, child in sorted(self.model.edges(), key=lambda x: (str(x[0]), str(x[1]))):
            statements.append(f"{names[parent]} -> {names[child]}")

        for node in sorted(nx.isolates(self.model), key=str):
            if node not in declared_nodes:
                statements.append(names[node])

        return "\n".join(["dag {", *statements, "}"])
