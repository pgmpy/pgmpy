from itertools import combinations

import numpy as np

try:
    from pyparsing import Combine, Literal, Optional, Regex, Word, alphas, nums
except ImportError as e:
    raise ImportError(
        f"{e}. pyparsing is required for using read/write methods. Please install using: pip install pyparsing."
    ) from None

from pgmpy.factors.discrete import DiscreteFactor, TabularCPD
from pgmpy.models import DiscreteBayesianNetwork, DiscreteMarkovNetwork
from pgmpy.readwrite._base import BaseReader, BaseWriter
from pgmpy.utils import compat_fns
from pgmpy.utils._warnings import _warn_external


class UAIReader(BaseReader):
    """
    Initialize an instance of UAI reader class

    Parameters
    ----------
    path : file or str
        Path of the file containing UAI information.

    string : str
        String containing UAI information.

    Examples
    --------
    >>> from pgmpy.readwrite import UAIReader, UAIWriter
    >>> from pgmpy.example_models import load_model
    >>> model = load_model("bnlearn/asia")
    >>> writer = UAIWriter(model)
    >>> writer.write("asia.uai")
    >>> reader = UAIReader("asia.uai")
    >>> model = reader.read()

    References
    ----------
    - :footcite:t:`uai_2022_format`
    - :footcite:t:`uai_2008_format`
    """

    _tags = {"name": "uai"}

    def __init__(self, path=None, string=None):
        super().__init__(path=path, string=string)
        if path is not None:
            with open(path) as f:
                self.network = f.read()
        else:
            self.network = string

        if "#" in self.network:
            self.network = Regex("#.*").suppress().transform_string(self.network)  # removing comments from the file

        self.grammar = self.get_grammar()
        self.network_type = self.get_network_type()
        self.variables = self.get_variables()
        self.domain = self.get_domain()
        self.edges = self.get_edges()
        self.tables = self.get_tables()
        self.functions = self.get_functions()

    def get_grammar(self):
        """
        Returns the grammar of the UAI file.
        """
        network_name = Word(alphas).set_results_name("network_name")
        no_variables = Word(nums).set_results_name("no_variables")
        grammar = network_name + no_variables
        self.no_variables = int(grammar.parse_string(self.network)["no_variables"])
        domain_variables = (Word(nums) * self.no_variables).set_results_name("domain_variables")
        grammar += domain_variables
        no_functions = Word(nums).set_results_name("no_functions")
        grammar += no_functions
        self.no_functions = int(grammar.parse_string(self.network)["no_functions"])
        integer = Word(nums).set_parse_action(lambda t: int(t[0]))
        for function in range(0, self.no_functions):
            scope_grammar = Word(nums).set_results_name("fun_scope_" + str(function))
            grammar += scope_grammar
            function_scope = grammar.parse_string(self.network)["fun_scope_" + str(function)]
            function_grammar = ((integer) * int(function_scope)).set_results_name("fun_" + str(function))
            grammar += function_grammar

        floatnumber = Combine(Word(nums) + Optional(Literal(".") + Optional(Word(nums))))
        for function in range(0, self.no_functions):
            no_values_grammar = Word(nums).set_results_name("fun_no_values_" + str(function))
            grammar += no_values_grammar
            no_values = grammar.parse_string(self.network)["fun_no_values_" + str(function)]
            values_grammar = ((floatnumber) * int(no_values)).set_results_name("fun_values_" + str(function))
            grammar += values_grammar
        return grammar

    def get_network_type(self):
        """
        Returns the type of network defined by the file.

        Returns
        -------
        string : str
            String containing network type.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.get_network_type()
        'BAYES'
        """
        network_type = self.grammar.parse_string(self.network)
        return network_type["network_name"]

    def get_variables(self):
        """
        Returns a list of variables.
        Each variable is represented by an index of list.
        For example if the no of variables are 4 then the list will be
        [var_0, var_1, var_2, var_3]

        Returns
        -------
        list: list of variables

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.get_variables()
        ['var_0', 'var_1', 'var_2', 'var_3', 'var_4', 'var_5', 'var_6', 'var_7']
        """
        variables = []
        for var in range(0, self.no_variables):
            var_name = "var_" + str(var)
            variables.append(var_name)
        return variables

    def get_domain(self):
        """
        Returns the dictionary of variables with keys as variable name
        and values as domain of the variables.

        Returns
        -------
        dict: dictionary containing variables and their domains

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.get_domain() # doctest: +NORMALIZE_WHITESPACE
        {'var_0': '2', 'var_1': '2', 'var_2': '2', 'var_3': '2',
        'var_4': '2', 'var_5': '2', 'var_6': '2', 'var_7': '2'}
        """
        domain = {}
        var_domain = self.grammar.parse_string(self.network)["domain_variables"]
        for var in range(0, len(var_domain)):
            domain["var_" + str(var)] = var_domain[var]
        return domain

    def get_edges(self):
        """
        Returns the edges of the network.

        Returns
        -------
        set: set containing the edges of the network

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> sorted(reader.get_edges()) # doctest: +NORMALIZE_WHITESPACE
        [('var_0', 'var_6'), ('var_1', 'var_2'), ('var_3', 'var_2'), ('var_3', 'var_7'),
        ('var_4', 'var_3'), ('var_5', 'var_1'), ('var_5', 'var_4'), ('var_6', 'var_3')]
        """
        edges = []
        for function in range(0, self.no_functions):
            function_variables = self.grammar.parse_string(self.network)["fun_" + str(function)]
            if isinstance(function_variables, int):
                function_variables = [function_variables]
            if self.network_type == "BAYES":
                child_var = "var_" + str(function_variables[-1])
                function_variables = function_variables[:-1]
                for var in function_variables:
                    edges.append(("var_" + str(var), child_var))
            elif self.network_type == "MARKOV":
                function_variables = ["var_" + str(var) for var in function_variables]
                edges.extend(list(combinations(function_variables, 2)))
        return set(edges)

    def get_functions(self):
        """
        Returns a list of function scopes.
        Each function scope is a list of variables in the scope.

        Returns
        -------
        list: list of lists containing variables in each function scope

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.get_functions() # doctest: +NORMALIZE_WHITESPACE
        [['var_0'], ['var_5', 'var_1'], ['var_3', 'var_1', 'var_2'], ['var_6', 'var_4', 'var_3'],
        ['var_5', 'var_4'], ['var_5'], ['var_0', 'var_6'], ['var_3', 'var_7']]
        """
        functions = []
        for function in range(0, self.no_functions):
            function_variables = self.grammar.parse_string(self.network)["fun_" + str(function)]
            if isinstance(function_variables, int):
                function_variables = [function_variables]
            functions.append(["var_" + str(var) for var in function_variables])
        return functions

    def get_tables(self):
        """
        Returns list of tuple of child variable and CPD in case of Bayesian
        and list of tuple of scope of variables and values in case of Markov.

        Returns
        -------
        list : list of tuples of child variable and values in Bayesian
            list of tuples of scope of variables and values in case of Markov.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.get_tables() # doctest: +NORMALIZE_WHITESPACE
        [('var_0', ['0.01', '0.99']), ('var_1', ['0.6', '0.3', '0.4', '0.7']),
        ('var_2', ['0.9', '0.8', '0.7', '0.1', '0.1', '0.2', '0.3', '0.9']),
        ('var_3', ['1.0', '1.0', '1.0', '0.0', '0.0', '0.0', '0.0', '1.0']),
        ('var_4', ['0.1', '0.01', '0.9', '0.99']), ('var_5', ['0.5', '0.5']),
        ('var_6', ['0.05', '0.01', '0.95', '0.99']),
        ('var_7', ['0.98', '0.05', '0.02', '0.95'])]
        """
        tables = []
        for function in range(0, self.no_functions):
            function_variables = self.grammar.parse_string(self.network)["fun_" + str(function)]
            if isinstance(function_variables, int):
                function_variables = [function_variables]
            if self.network_type == "BAYES":
                child_var = "var_" + str(function_variables[-1])
                values = self.grammar.parse_string(self.network)["fun_values_" + str(function)]
                tables.append((child_var, list(values)))
            elif self.network_type == "MARKOV":
                function_variables = ["var_" + str(var) for var in function_variables]
                values = self.grammar.parse_string(self.network)["fun_values_" + str(function)]
                tables.append((function_variables, list(values)))
        return tables

    def read(self):
        """
        Returns an instance of Bayesian Model or Markov Model.
        Variables are in the pattern var_0, var_1, var_2 where var_0 is
        0th index variable, var_1 is 1st index variable.

        Returns
        -------
        model: an instance of Bayesian or Markov Model.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIReader, UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.write("asia.uai")
        >>> reader = UAIReader("asia.uai")
        >>> reader.read() # doctest: +ELLIPSIS
        <pgmpy.models.DiscreteBayesianNetwork.DiscreteBayesianNetwork object at 0x...>
        """
        if self.network_type == "BAYES":
            model = DiscreteBayesianNetwork()
            model.add_nodes_from(self.variables)
            model.add_edges_from(self.edges)

            tabular_cpds = []
            for (child_var, values), function_vars in zip(self.tables, self.functions):
                states = int(self.domain[child_var])
                values = np.fromiter(values, dtype=float)
                values = values.reshape(states, values.size // states)
                parents = list(reversed(function_vars[:-1]))
                if len(parents) == 0:
                    tabular_cpds.append(TabularCPD(child_var, states, values))
                else:
                    tabular_cpds.append(
                        TabularCPD(
                            child_var,
                            states,
                            values,
                            evidence=parents,
                            evidence_card=[int(self.domain[var]) for var in parents],
                        )
                    )

            model.add_cpds(*tabular_cpds)
            return model

        elif self.network_type == "MARKOV":
            model = DiscreteMarkovNetwork(self.edges)

            factors = []
            for table in self.tables:
                variables = table[0]
                cardinality = [int(self.domain[var]) for var in variables]
                value = list(map(float, table[1]))
                factor = DiscreteFactor(variables=variables, cardinality=cardinality, values=value)
                factors.append(factor)

            model.add_factors(*factors)
            return model


class UAIWriter(BaseWriter):
    """
    Initialize an instance of UAI writer class

    Parameters
    ----------
    model: A Bayesian or Markov model
        The model to write

    round_values: int (default: None)
        The number to decimals to which to round the probability values. If None, keeps all decimals points.

    Examples
    --------
    >>> from pgmpy.readwrite import UAIWriter
    >>> from pgmpy.example_models import load_model
    >>> model = load_model("bnlearn/asia")
    >>> writer = UAIWriter(model)
    >>> writer.write("asia.uai")
    """

    _tags = {
        "name": "uai",
        "supported_graph_types": [DiscreteBayesianNetwork, DiscreteMarkovNetwork],
        "capability:parameters": True,
    }

    def __init__(self, model, round_values=None):
        super().__init__(model)
        self.network_type = "BAYES" if isinstance(model, DiscreteBayesianNetwork) else "MARKOV"
        self.round_values = round_values
        self.no_nodes = self.get_nodes()
        self.domain = self.get_domain()
        self.functions = self.get_functions()
        self.tables = self.get_tables()

    def __str__(self):
        """
        Returns the UAI file as a string.
        """
        network = self.network_type + "\n"
        network += self.no_nodes + "\n"
        domain = sorted(self.domain.items(), key=lambda x: (x[1], x[0]))
        network += " ".join([var[1] for var in domain]) + "\n"
        network += str(len(self.functions)) + "\n"
        for fun in self.functions:
            network += str(len(fun)) + " "
            network += " ".join(fun) + "\n"
        network += "\n"
        for table in self.tables:
            network += str(len(table)) + "\n"
            network += " ".join(table) + "\n"
        return network[:-1]

    def get_nodes(self):
        """
        Adds variables to the network.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.get_nodes()
        '8'
        """
        no_nodes = len(self.model.nodes())
        return str(no_nodes)

    def get_domain(self):
        """
        Adds domain of each variable to the network.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.get_domain()
        {'asia': '2', 'bronc': '2', 'dysp': '2', 'either': '2', 'lung': '2', 'smoke': '2', 'tub': '2', 'xray': '2'}
        """
        if isinstance(self.model, DiscreteBayesianNetwork):
            cpds = self.model.get_cpds()
            cpds.sort(key=lambda x: x.variable)
            domain = {}
            for cpd in cpds:
                domain[cpd.variable] = str(cpd.variable_card)
            return domain
        elif isinstance(self.model, DiscreteMarkovNetwork):
            factors = self.model.get_factors()
            domain = {}
            for factor in factors:
                variables = factor.variables
                for var in variables:
                    if var not in domain:
                        domain[var] = str(factor.get_cardinality([var])[var])
            return domain
        else:
            raise TypeError("Model must be an instance of Markov or Bayesian model.")

    def get_functions(self):
        """
        Adds functions to the network.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.get_functions() # doctest: +NORMALIZE_WHITESPACE
        [['0'], ['5', '1'], ['3', '1', '2'], ['6', '4', '3'],
        ['5', '4'], ['5'], ['0', '6'], ['3', '7']]
        """
        if isinstance(self.model, DiscreteBayesianNetwork):
            cpds = self.model.get_cpds()
            cpds.sort(key=lambda x: x.variable)
            variables = sorted(self.domain.items(), key=lambda x: (x[1], x[0]))
            functions = []
            for cpd in cpds:
                child_var = cpd.variable
                evidence = cpd.variables[:0:-1]
                function = [str(variables.index((var, self.domain[var]))) for var in evidence]
                function.append(str(variables.index((child_var, self.domain[child_var]))))
                functions.append(function)
            return functions
        elif isinstance(self.model, DiscreteMarkovNetwork):
            factors = self.model.get_factors()
            functions = []
            variables = sorted(self.domain.items(), key=lambda x: (x[1], x[0]))
            for factor in factors:
                scope = factor.scope()
                function = [str(variables.index((var, self.domain[var]))) for var in scope]
                functions.append(function)
            return functions
        else:
            raise TypeError("Model must be an instance of Markov or Bayesian model.")

    def get_tables(self):
        """
        Adds tables to the network.

        Examples
        --------
        >>> from pgmpy.readwrite import UAIWriter
        >>> from pgmpy.example_models import load_model
        >>> model = load_model("bnlearn/asia")
        >>> writer = UAIWriter(model)
        >>> writer.get_tables() # doctest: +NORMALIZE_WHITESPACE
        [['0.01', '0.99'], ['0.6', '0.3', '0.4', '0.7'],
        ['0.9', '0.8', '0.7', '0.1', '0.1', '0.2', '0.3', '0.9'],
        ['1.0', '1.0', '1.0', '0.0', '0.0', '0.0', '0.0', '1.0'],
        ['0.1', '0.01', '0.9', '0.99'], ['0.5', '0.5'],
        ['0.05', '0.01', '0.95', '0.99'], ['0.98', '0.05', '0.02', '0.95']]
        """
        if isinstance(self.model, DiscreteBayesianNetwork):
            cpds = self.model.get_cpds()
            cpds.sort(key=lambda x: x.variable)
            tables = []
            for cpd in cpds:
                values = list(
                    map(
                        str,
                        compat_fns.to_numpy(cpd.values.ravel(), decimals=self.round_values),
                    )
                )
                tables.append(values)
            return tables
        elif isinstance(self.model, DiscreteMarkovNetwork):
            factors = self.model.get_factors()
            tables = []
            for factor in factors:
                values = list(
                    map(
                        str,
                        compat_fns.to_numpy(factor.values.ravel(), decimals=self.round_values),
                    )
                )
                tables.append(values)
            return tables
        else:
            raise TypeError("Model must be an instance of Markov or Bayesian model.")

    def write_uai(self, filename):
        _warn_external(
            "`UAIWriter.write_uai` is deprecated since v1.1.0 and will be removed in v2.0. "
            "Use `UAIWriter.write` instead.",
            FutureWarning,
        )
        self.write(filename)
