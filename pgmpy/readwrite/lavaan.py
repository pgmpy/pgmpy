import re

from pyparsing import Group, Suppress, Word, ZeroOrMore, alphanums, one_of

from pgmpy.base import DAG
from pgmpy.models import SEM, SEMGraph
from pgmpy.readwrite._base import BaseReader, BaseWriter
from pgmpy.utils._warnings import _warn_external


class LavaanReader(BaseReader):
    """
    Reads a DAG or a SEM in lavaan syntax.

    Reads the regressions (``~``), latent variables (``=~``) and residual correlations (``~~``), and skips intercepts,
    variances and comments. Other syntax, such as the modifier in ``y ~ 0.5*x``, raises a ``ParseException``. Returns
    a ``SEM`` if ``model_class`` is ``SEM`` or a subclass of it, and otherwise a ``DAG``, which drops the residual
    correlations with a warning. For the syntax, see http://lavaan.ugent.be/tutorial/syntax1.html

    Parameters
    ----------
    path : str or os.PathLike
        Path of the file.

    string : str
        The model in lavaan syntax.

    model_class : type (default: pgmpy.base.DAG)
        ``SEM`` or a subclass of it gives a ``SEM``, and any other class a ``DAG``. ``SEM.load`` sets it to the
        calling class.

    Examples
    --------
    >>> from pgmpy.readwrite import LavaanReader
    >>> dag = LavaanReader(string="L =~ X + Y\\nY ~ X").read()
    >>> sorted(dag.edges())
    [('L', 'X'), ('L', 'Y'), ('X', 'Y')]
    >>> dag.latents
    {'L'}
    """

    _tags = {"name": "lavaan"}

    def __init__(self, path=None, string=None, model_class: type = DAG):
        super().__init__(path=path, string=string)
        if path is not None:
            with open(path, encoding="utf-8") as f:
                self.lines = f.readlines()
        else:
            self.lines = string.split("\n")
        self.model_class = model_class

    def read(self) -> DAG | SEM:
        """
        Returns the DAG or SEM read from the file/string.
        """
        # Step 1: Define the grammar of a statement: variables joined by "+" on both sides of "=~", "~~" or "~".
        variables = Group(Word(alphanums + "_.") + ZeroOrMore(Suppress("+") + Word(alphanums + "_.")))
        statement = variables + one_of("=~ ~~ ~") + variables

        # Step 2: Parse each line without its comment. "L =~ X" is a latent L measured by X, "Y ~ X" a regression of
        #         Y on X, where the intercept "1" is skipped, and "X ~~ Y" a residual correlation, where variances
        #         such as "X ~~ X" are skipped.
        ebunch = []
        latents = []
        err_corr = []
        for line in self.lines:
            line = line.split("#")[0].strip()
            if line == "":
                continue
            lefts, operator, rights = statement.parse_string(line, parse_all=True)
            for left in lefts:
                if operator == "=~":
                    latents.append(left)
                for right in rights:
                    if operator == "=~":
                        ebunch.append((left, right))
                    elif operator == "~" and right != "1":
                        ebunch.append((right, left))
                    elif operator == "~~" and right != left:
                        err_corr.append((left, right))

        # Step 3: Build the SEM, or the DAG, which keeps the variables of the residual correlations as nodes but not
        #         the correlations.
        if issubclass(self.model_class, SEM):
            return self.model_class.from_graph(ebunch=ebunch, latents=latents, err_corr=err_corr)
        if err_corr:
            _warn_external(
                f"Residual correlations {err_corr} are ignored in DAG. Use the SEM class to keep them.",
                UserWarning,
            )
        dag = DAG(ebunch=ebunch, latents=latents)
        for u, v in err_corr:
            dag.add_nodes_from([u, v])
        return dag


class LavaanWriter(BaseWriter):
    """
    Writes a DAG or a SEM in lavaan syntax.

    Each latent is written as measured by its observed children (``L =~ X + Y``), or by its latent children if it has
    no observed ones, as in a second-order factor (``g =~ f1 + f2``). The other edges are written as regressions
    (``Y ~ X``), and the residual correlations of a SEM as ``X ~~ Y``. lavaan can't declare a variable on its own, so
    isolated nodes are not written, and a latent without children loses its role. Node names are written with ``str``
    and raise a ``ValueError`` if lavaan can't read them. The parameters of a model are not written.

    Parameters
    ----------
    model : pgmpy.base.DAG or pgmpy.models.SEMGraph
        The DAG or SEM to write.

    Examples
    --------
    >>> from pgmpy.base import DAG
    >>> from pgmpy.readwrite import LavaanWriter
    >>> dag = DAG([("L", "X"), ("L", "Y"), ("X", "Y"), ("Z", "Y")], latents={"L"})
    >>> print(LavaanWriter(dag))
    L =~ X + Y
    Y ~ X + Z

    References
    ----------
    lavaan syntax: http://lavaan.ugent.be/tutorial/syntax1.html
    """

    _tags = {
        "name": "lavaan",
        "supported_graph_types": [DAG, SEMGraph],
        "capability:parameters": False,
        "default_for": SEMGraph,
    }

    def __str__(self) -> str:
        # Step 1: Get the graph and the residual correlations of the DAG or SEM.
        if isinstance(self.model, SEMGraph):
            graph = self.model.graph
            err_corr = self.model.err_graph.edges()
        else:
            graph = self.model
            err_corr = []

        # Step 2: Check that lavaan can read the name of each node: a letter, or a "." not followed by a digit, then
        #         letters, digits, "_" and ".".
        invalid_names = []
        for node in graph.nodes():
            if re.fullmatch(r"(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9_.]*", str(node)) is None:
                invalid_names.append(str(node))
        if invalid_names:
            raise ValueError(
                f"lavaan can't read the node names {sorted(invalid_names)}. A lavaan name starts with a letter, or a "
                "'.' not followed by a digit, and has only letters, digits, '_' and '.'."
            )

        # Step 3: Write each latent as measured by its observed children, or by its latent children if it has no
        # observed ones, e.g. "L =~ X + Y" or "g =~ f1 + f2".
        statements = []
        measurements = set()
        for latent in sorted(self.model.latents, key=str):
            indicators = []
            for child in graph.successors(latent):
                if child not in self.model.latents:
                    indicators.append(child)
            if not indicators:
                indicators = list(graph.successors(latent))
            for child in indicators:
                measurements.add((latent, child))
            if indicators:
                statements.append(f"{latent} =~ {' + '.join(sorted(str(child) for child in indicators))}")

        # Step 4: Write the other edges into each node as a regression on its parents, e.g. "Y ~ X + Z".
        for node in sorted(graph.nodes(), key=str):
            parents = []
            for parent in graph.predecessors(node):
                if (parent, node) not in measurements:
                    parents.append(str(parent))
            if parents:
                statements.append(f"{node} ~ {' + '.join(sorted(parents))}")

        # Step 5: Write the residual correlations, e.g. "X ~~ Y".
        correlations = []
        for u, v in err_corr:
            correlations.append(" ~~ ".join(sorted((str(u), str(v)))))
        statements.extend(sorted(correlations))
        return "\n".join(statements)
