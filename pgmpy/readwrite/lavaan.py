from pgmpy.base import DAG
from pgmpy.models import SEM, SEMGraph
from pgmpy.readwrite._base import BaseReader, BaseWriter
from pgmpy.utils._warnings import _warn_external


class LavaanReader(BaseReader):
    """
    Reads a DAG or a SEM in lavaan syntax.

    Reads the regressions (``~``), latent variables (``=~``) and residual correlations (``~~``), and skips intercepts
    and comments. Returns a ``SEM`` if ``model_class`` is ``SEM`` or a subclass of it, and otherwise a ``DAG``, which
    drops the residual correlations with a warning. For the syntax, see http://lavaan.ugent.be/tutorial/syntax1.html

    Parameters
    ----------
    path : str or os.PathLike
        Path of the file.

    string : str
        The model in lavaan syntax.

    model_class : type (default: pgmpy.base.DAG)
        ``SEM`` or a subclass of it gives a ``SEM``, and any other class a ``DAG``. ``load`` sets it to the calling
        class.

    Examples
    --------
    >>> from pgmpy.readwrite import LavaanReader
    >>> dag = LavaanReader(string="L =~ X + Y\\nY ~ X").read()
    >>> sorted(dag.edges())
    [('L', 'X'), ('L', 'Y'), ('X', 'Y')]
    >>> dag.latents
    {'L'}
    """

    format_name = "lavaan"
    file_extensions = []
    accepts_model_class = True

    def __init__(self, path=None, string=None, model_class: type = DAG):
        super().__init__(path=path, string=string)
        if path is not None:
            with open(path) as f:
                self.lines = f.readlines()
        else:
            self.lines = string.split("\n")
        self.model_class = model_class

    def read(self) -> DAG | SEM:
        """
        Returns the DAG or SEM read from the file/string.
        """
        # Step 0: Check if pyparsing is installed
        try:
            from pyparsing import OneOrMore, Optional, Suppress, Word, alphanums
        except ImportError as e:
            raise ImportError(
                f"{e}. pyparsing is required for using lavaan syntax. Please install using: pip install pyparsing"
            ) from None

        # Step 1: Define the grammar for each type of string.
        var = Word(alphanums + "_.")
        reg_gram = (
            OneOrMore(var.setResultsName("predictors", listAllMatches=True) + Optional(Suppress("+")))
            + "~"
            + OneOrMore(var.setResultsName("covariates", listAllMatches=True) + Optional(Suppress("+")))
        )
        intercept_gram = var("inter_var") + "~" + Word("1")
        covar_gram = (
            var("covar_var1")
            + "~~"
            + OneOrMore(var.setResultsName("covar_var2", listAllMatches=True) + Optional(Suppress("+")))
        )
        latent_gram = (
            var("latent") + "=~" + OneOrMore(var.setResultsName("obs", listAllMatches=True) + Optional(Suppress("+")))
        )

        # Step 2: Initialize arguments and fill them by parsing each line.
        ebunch = []
        latents = []
        err_corr = []
        for line in self.lines:
            line = line.strip()
            if (line != "") and (not line.startswith("#")):
                if intercept_gram.matches(line):
                    continue
                elif reg_gram.matches(line):
                    results = reg_gram.parseString(line, parseAll=True)
                    for pred in results["predictors"]:
                        ebunch.extend([(covariate, pred) for covariate in results["covariates"]])
                elif covar_gram.matches(line):
                    results = covar_gram.parseString(line, parseAll=True)
                    for var in results["covar_var2"]:
                        err_corr.append((results["covar_var1"], var))

                elif latent_gram.matches(line):
                    results = latent_gram.parseString(line, parseAll=True)
                    latents.append(results["latent"])
                    ebunch.extend([(results["latent"], obs) for obs in results["obs"]])

        # Step 3: Build the SEM, or the DAG without the residual correlations.
        if issubclass(self.model_class, SEM):
            return self.model_class.from_graph(ebunch=ebunch, latents=latents, err_corr=err_corr)
        if err_corr:
            _warn_external(
                f"Residual correlations {err_corr} are ignored in DAG. Use the SEM class to keep them.",
                UserWarning,
            )
        return DAG(ebunch=ebunch, latents=latents)


class LavaanWriter(BaseWriter):
    """
    Writes a DAG or a SEM in lavaan syntax.

    Each latent is written as measured by its observed children (``L =~ X + Y``), or by its latent children if it has
    no observed ones, as in a second-order factor (``g =~ f1 + f2``). The other edges are written as regressions
    (``Y ~ X``), and the residual correlations of a SEM as ``X ~~ Y``. lavaan can't declare a variable on its own, so
    isolated nodes are not written, and a latent without children loses its role. Node names are written with ``str``
    and the parameters of a model are not written.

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

    format_name = "lavaan"
    file_extensions = []
    supported_models = (DAG, SEMGraph)

    def __str__(self) -> str:
        # Step 1: Get the graph and the residual correlations of the DAG or SEM.
        if isinstance(self.model, SEMGraph):
            graph = self.model.graph
            err_corr = self.model.err_graph.edges()
        else:
            graph = self.model
            err_corr = []

        # Step 2: Write each latent as measured by its observed children, or by its latent children if it has no
        # observed ones, e.g. "L =~ X + Y" or "g =~ f1 + f2".
        statements = []
        measurements = set()
        for latent in sorted(self.model.latents, key=str):
            observed_children = []
            latent_children = []
            for child in graph.successors(latent):
                if child in self.model.latents:
                    latent_children.append(child)
                else:
                    observed_children.append(child)
            indicators = observed_children if observed_children else latent_children
            indicator_names = []
            for child in indicators:
                measurements.add((latent, child))
                indicator_names.append(str(child))
            if indicator_names:
                statements.append(f"{latent} =~ {' + '.join(sorted(indicator_names))}")

        # Step 3: Write the other edges into each node as a regression on its parents, e.g. "Y ~ X + Z".
        for node in sorted(graph.nodes(), key=str):
            parents = []
            for parent in graph.predecessors(node):
                if (parent, node) not in measurements:
                    parents.append(str(parent))
            if parents:
                statements.append(f"{node} ~ {' + '.join(sorted(parents))}")

        # Step 4: Write the residual correlations, e.g. "X ~~ Y".
        correlations = []
        for u, v in err_corr:
            correlations.append(" ~~ ".join(sorted((str(u), str(v)))))
        statements.extend(sorted(correlations))
        return "\n".join(statements)
