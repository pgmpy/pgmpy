import re

import networkx as nx
import numpy as np

from pgmpy.base import DAG
from pgmpy.factors.continuous import LinearGaussianCPD
from pgmpy.models import LinearGaussianBayesianNetwork
from pgmpy.readwrite._base import BaseReader, BaseWriter


class DagittyReader(BaseReader):
    """
    Reads a DAG in dagitty syntax.

    Returns an instance of ``model_class``, or a ``LinearGaussianBayesianNetwork`` if the edges have ``beta``
    coefficients. For the syntax, see https://www.dagitty.net/manual-3.x.pdf#page=3 and
    https://github.com/jtextor/dagitty/blob/7a657776dc8f5e5ba4e323edb028e2c2aaf29327/gui/js/dagitty.js#L3417

    Parameters
    ----------
    path : str or os.PathLike
        Path of the file.

    string : str
        The DAG in dagitty syntax.

    model_class : type (default: pgmpy.base.DAG)
        The class of the returned graph if the edges have no ``beta`` coefficients. It must be ``DAG`` or a subclass.

    Examples
    --------
    ``DagittyReader`` is used by the ``load`` method of ``DAG`` and its subclasses, which also accepts a file-like
    object.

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

    A subclass of ``DAG`` names the format, since its default format is a different one:

    >>> from pgmpy.models import DiscreteBayesianNetwork
    >>> model = DiscreteBayesianNetwork.load(io.StringIO("dag { X -> Y }"), filetype="dagitty")
    >>> type(model).__name__
    'DiscreteBayesianNetwork'
    """

    format_name = "dagitty"
    file_extensions = []
    structure_only = True

    def __init__(self, path=None, string=None, model_class: type[DAG] = DAG):
        super().__init__(path=path, string=string)
        if path is not None:
            with open(path) as f:
                self.lines = f.readlines()
        else:
            self.lines = string.split("\n")
        self.model_class = model_class

    def read(self) -> DAG:
        """
        Returns the DAG read from the file/string.
        """
        lines = self.lines

        def is_edge_token(token):
            return isinstance(token, str) and set(token) <= set(edge_chars)

        def handle_edge_stat(edge_stat, latents, ebunch, betas):
            # Step 1: A string is a single variable.
            # ParseResults type is resolved at call time (ParseResults imported later)
            if not isinstance(edge_stat, ParseResults) and not isinstance(edge_stat, list):
                return {edge_stat.strip('"').strip("'").rstrip(",")}

            # Step 2: Otherwise it is a sequence of variables and groups, which edge tokens may join, e.g. {a b} or
            #         a -> {b c} -> d. Resolve each variable or group once.
            all_vars = set()
            left_vars = None
            token = None
            for index, item in enumerate(edge_stat):
                if is_edge_token(item):
                    token = item
                    continue

                # Step 2.1: Parse `edge` [beta=float]
                if isinstance(item, ParseResults) and isinstance(item[0], str) and item[0] == "beta":
                    source = edge_stat[index - 3]
                    target = edge_stat[index - 1]
                    if target not in betas:
                        betas[target] = {}
                    betas[target][source] = item[1]
                    continue

                right_vars = handle_edge_stat(item, latents, ebunch, betas)
                all_vars.update(right_vars)

                # Step 2.2: Add an edge between every pair of variables on either side of an edge token. A
                #           bidirected edge becomes a latent common cause of its two variables.
                if token is not None:
                    for left_var in sorted(left_vars):
                        for right_var in sorted(right_vars):
                            if token == "->":
                                ebunch.append((left_var, right_var))
                            elif token == "<-":
                                ebunch.append((right_var, left_var))
                            elif token == "<->":
                                latent_var = (
                                    f"u_{left_var}_{right_var}" if left_var < right_var else f"u_{right_var}_{left_var}"
                                )
                                latents.append(latent_var)
                                ebunch.append((latent_var, left_var))
                                ebunch.append((latent_var, right_var))
                                all_vars.add(latent_var)
                            else:
                                raise ValueError(
                                    f"Edge type '{token}' in '{left_var} {token} {right_var}' is not supported in a "
                                    "DAG. Use '->', '<-' or '<->'."
                                )
                left_vars = right_vars
                token = None

            return all_vars

        def split_at_betas(lines):

            # allow single or double quoted names before arrow when splitting on beta annotations
            split_regex = r'(?<=\])\s+(?=[\w"\'`]+\s*->)'
            new_dag_lines = []
            for line in lines:
                split_lines = re.split(split_regex, line)
                new_dag_lines.extend(split_lines)
            return new_dag_lines

        # Step 0: Check if pyparsing is installed
        try:
            from pyparsing import (
                Combine,
                Group,
                OneOrMore,
                Optional,
                ParseResults,
                QuotedString,
                Suppress,
                Word,
                ZeroOrMore,
                alphanums,
                nestedExpr,
                pyparsing_common,
            )
        except ImportError as e:
            raise ImportError(
                f"{e}. pyparsing is required for using dagitty syntax. Please install using: pip install pyparsing"
            ) from None

        # Step 1: Strip the optional graph type header, with an optional graph name, and the braces around the
        #         statements. Without a header, the input is a list of statements of a DAG.
        lines = split_at_betas(lines)
        header_match = re.match(
            r"\s*(dag|mag|pag|pdag)(?:\s+\w+)?\s*\{(.*)\}\s*$", "\n".join(lines), flags=re.IGNORECASE | re.DOTALL
        )
        if header_match is not None:
            graph_type = header_match.group(1).lower()
            if graph_type in ("mag", "pag"):
                raise ValueError(f"dagitty {graph_type} graphs are not supported. DagittyReader reads dag graphs.")
            lines = header_match.group(2).split("\n")

        # Step 2: DAGitty Grammar in pyparsing
        # Variable name like X.1, a_b, 123. Support single or double quoted names with spaces
        var = Word(alphanums + "_" + ".") ^ QuotedString('"') ^ QuotedString("'")
        option = nestedExpr("[", "]")
        var_stat = var + Optional(option)
        subgraph = nestedExpr("{", "}")
        var_or_subgraph = subgraph ^ var

        edge_chars = "><-"
        edge = Word(edge_chars)

        beta = Suppress("[") + Group(Word("beta") + Suppress("=") + pyparsing_common.number()) + Suppress("]")

        edge_relation = (
            var_or_subgraph + OneOrMore(edge + var_or_subgraph) + Optional(beta.setResultsName("annotation"))
        )

        bb_re = Combine("bb=" + QuotedString('"'))
        pos_re = Combine("[pos=" + QuotedString('"') + "]")

        statement = (
            edge_relation.setResultsName("edge_stat*")
            ^ var_stat.setResultsName("var_stat*")
            ^ subgraph.setResultsName("edge_stat*")  # <-- Add subgraph as a valid statement
            ^ bb_re
            ^ pos_re
        )

        dagitty_line = ZeroOrMore(statement + Optional(";"))

        # Step 3: Parse lines
        ebunch = []
        roles = {"outcomes": [], "exposures": [], "latents": []}
        latents = roles["latents"]
        betas = {}
        nodes = set()
        for line in lines:
            line = line.strip()
            if line != "":
                results = dagitty_line.parseString(line, parseAll=True)

                for var_stat in results.get("var_stat", []):
                    name = var_stat[0]
                    if isinstance(name, str):
                        name = name.strip("\"'")
                    nodes.add(name)
                    if len(var_stat) == 2:
                        # Step 3.1: Read the roles among the options of the variable, e.g. [pos="0,1", latent].
                        option_text = re.sub(r'"[^"]*"', "", " ".join(str(token) for token in var_stat[1]))
                        for option in re.split(r"[,\s]+", option_text.lower()):
                            if option.startswith(("latent", "unobserved")) or option in ("l", "u"):
                                roles["latents"].append(name)
                            elif option.startswith("outcome") or option.startswith("o"):
                                roles["outcomes"].append(name)
                            elif option.startswith("exposure") or option.startswith("e"):
                                roles["exposures"].append(name)
                for edge_stat in results.get("edge_stat", []):
                    nodes.update(handle_edge_stat(edge_stat, latents, ebunch, betas))

        for e in ebunch:
            nodes.add(e[0])
            nodes.add(e[1])

        # Step 4: Build the graph, or a LinearGaussianBayesianNetwork if the edges have beta coefficients.
        if len(betas) == 0:
            dag = self.model_class(ebunch=ebunch, roles=roles)
            dag.add_nodes_from(nodes)
            return dag
        else:
            lgbn = LinearGaussianBayesianNetwork(ebunch=ebunch, roles=roles)
            lgbn.add_nodes_from(nodes)

            std = 1
            intercept = 0

            rng = np.random.default_rng()
            cpds = []
            for i, var in enumerate(lgbn.nodes()):
                parents = lgbn.get_parents(var)
                if var not in betas:
                    betas[var] = {}

                beta = rng.normal(loc=0, scale=1, size=(len(parents) + 1))
                beta[0] = intercept

                for i, ev in enumerate(parents):
                    if ev in betas[var]:
                        beta[i + 1] = betas[var][ev]

                cpd = LinearGaussianCPD(
                    variable=var,
                    beta=beta,
                    std=std,
                    evidence=parents,
                )

                cpds.append(cpd)
            lgbn.add_cpds(*cpds)

            return lgbn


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

    format_name = "dagitty"
    file_extensions = []
    supported_models = (DAG,)

    def __str__(self) -> str:
        # Step 1: Name each node, quoting the names that dagitty can't read unquoted.
        names = {}
        for node in self.model.nodes():
            name = str(node)
            if re.fullmatch(r"[0-9A-Za-z_.]+", name) is None:
                name = f'"{name}"'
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

        content = "\n".join(statements)
        if content:
            return f"dag {{\n{content}\n}}"
        else:
            return "dag {\n}"
