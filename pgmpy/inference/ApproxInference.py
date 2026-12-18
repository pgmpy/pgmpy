import itertools

import numpy as np

from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.models import DiscreteBayesianNetwork, DynamicBayesianNetwork
from pgmpy.utils import compat_fns
from pgmpy.utils._random import _rename_to_rng


class ApproxInference:
    """
    Initializes the Approximate Inference class.

    Parameters
    ----------
    model: Instance of pgmpy.models.DiscreteBayesianNetwork or pgmpy.models.DynamicBayesianNetwork

    Examples
    --------
    >>> from pgmpy.example_models import load_model
    >>> model = load_model("bnlearn/alarm")
    >>> infer = ApproxInference(model)
    """

    def __init__(self, model):
        if not isinstance(model, (DiscreteBayesianNetwork, DynamicBayesianNetwork)):
            raise ValueError(
                f"model should either be a Bayesian Network or Dynamic Bayesian Network. Got {type(model)}."
            )
        model.check_model()
        self.model = model

    @staticmethod
    def _get_factor_from_df(df, state_names):
        """
        Takes a groupby dataframe and converts it into a pgmpy.factors.discrete.DiscreteFactor object.
        """
        variables = list(df.index.names)
        if len(variables) == 1:
            df_index = state_names[variables[0]]
        else:
            df_index = itertools.product(*[state_names[var] for var in variables])
        # state_names = {var: list(df.index.unique(var)) for var in variables}
        cardinality = [len(state_names[var]) for var in variables]
        return DiscreteFactor(
            variables=variables,
            cardinality=cardinality,
            values=df.reindex(df_index).fillna(0).values,
            state_names=state_names,
        )

    def get_distribution(self, samples, variables, state_names=None, joint=True):
        """
        Computes distribution of `variables` from given data `samples`.

        Parameters
        ----------
        samples: pandas.DataFrame
            A dataframe of samples generated from the model.

        variables: list (array-like)
            A list of variables whose distribution needs to be computed.

        state_names: dict (default: None)
            A dict of state names for each variable in `variables` in the form {variable_name: list of states}.
            If None, inferred from the data but is possible that the final distribution misses some states.

        joint: boolean
            If joint=True, computes the joint distribution over `variables`.
            Else, returns a dict with marginal distribution of each variable in
            `variables`.
        """
        if isinstance(variables, (set, tuple)):
            variables = list(variables)

        if joint == True:
            return self._get_factor_from_df(
                samples.groupby(variables, observed=False).size() / samples.shape[0],
                state_names,
            )
        else:
            return {
                var: self._get_factor_from_df(
                    samples.groupby([var], observed=False).size() / samples.shape[0],
                    state_names,
                )
                for var in variables
            }

    def get_weighted_distribution(self, samples, variables, state_names=None, joint=True):
        """
        Computes weighted distribution of `variables` from given weighted `samples`.
        Uses the `_weight` column in the samples DataFrame to compute importance-weighted
        probability distributions.

        Parameters
        ----------
        samples: pandas.DataFrame
            A dataframe of weighted samples with a `_weight` column.

        variables: list (array-like)
            A list of variables whose distribution needs to be computed.

        state_names: dict (default: None)
            A dict of state names for each variable in `variables` in the form {variable_name: list of states}.
            If None, inferred from the data but is possible that the final distribution misses some states.

        joint: boolean
            If joint=True, computes the joint distribution over `variables`.
            Else, returns a dict with marginal distribution of each variable in
            `variables`.

        Returns
        -------
        Probability distribution: pgmpy.factors.discrete.DiscreteFactor or dict
            The weighted probability distribution.
        """
        if isinstance(variables, (set, tuple)):
            variables = list(variables)

        total_weight = samples["_weight"].sum()

        if joint:
            return self._get_factor_from_df(
                samples.groupby(variables, observed=False)["_weight"].sum() / total_weight,
                state_names,
            )
        else:
            return {
                var: self._get_factor_from_df(
                    samples.groupby([var], observed=False)["_weight"].sum() / total_weight,
                    state_names,
                )
                for var in variables
            }

    @_rename_to_rng("seed")
    def query(
        self,
        variables,
        n_samples=int(1e4),
        samples=None,
        evidence=None,
        virtual_evidence=None,
        joint=True,
        state_names=None,
        show_progress=True,
        seed=None,
        sampling_algorithm="rejection",
        rng: int | np.random.Generator | None = None,
    ):
        """
        Method for doing approximate inference based on sampling in Bayesian
        Networks and Dynamic Bayesian Networks.

        Parameters
        ----------
        variables: list
            List of variables for which the probability distribution needs to be calculated.

        n_samples: int
            The number of samples to generate for computing the distributions. Higher `n_samples`
            results in more accurate results at the cost of more computation time.

        samples: pd.DataFrame (default: None)
            If provided, uses these samples to compute the distribution instead
            of generating samples. `samples` **must** conform with the provided
            `evidence` and `virtual_evidence`.

        evidence: dict (default: None)
            The observed values. A dict key, value pair of the form {var: state_name}.

        virtual_evidence: list (default: None)
            A list of pgmpy.factors.discrete.TabularCPD representing the virtual/soft
            evidence.

        state_names: dict (default: None)
            A dict of state names for each variable in `variables` in the form {variable_name: list of states}.
            If None, inferred from the data but is possible that the final distribution misses some states.

        show_progress: boolean (default: True)
            If True, shows a progress bar when generating samples.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        sampling_algorithm: str (default: 'rejection')
            The sampling algorithm to use. Options:
                - 'rejection': Uses rejection sampling via model.simulate(). Default and backwards-compatible.
                - 'likelihood_weighting': Uses likelihood weighted sampling which is more efficient
                  when evidence has low prior probability. Only supported for DiscreteBayesianNetwork.

        Returns
        -------
        Probability distribution: pgmpy.factors.discrete.TabularCPD
            The queried probability distribution.

        Examples
        --------
        >>> from pgmpy.example_models import load_model
        >>> from pgmpy.inference import ApproxInference
        >>> model = load_model("bnlearn/alarm")
        >>> infer = ApproxInference(model)
        >>> infer.query(variables=["HISTORY"])  # doctest: +ELLIPSIS
        <DiscreteFactor representing phi(HISTORY:2) at 0x...>
        >>> infer.query(variables=["HISTORY", "CVP"], joint=True)  # doctest: +ELLIPSIS
        <DiscreteFactor representing phi(HISTORY:2, CVP:3) at 0x...>
        >>> infer.query(
        ...     variables=["HISTORY", "CVP"], joint=False
        ... )  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        {'HISTORY': <DiscreteFactor representing phi(HISTORY:2) at 0x...>,
         'CVP': <DiscreteFactor representing phi(CVP:3) at 0x...>}
        >>> infer.query(
        ...     variables=["HISTORY"],
        ...     evidence={"PVSAT": "LOW"},
        ...     sampling_algorithm="likelihood_weighting",
        ... )  # doctest: +ELLIPSIS
        <DiscreteFactor representing phi(HISTORY:2) at 0x...>
        """
        if sampling_algorithm not in ("rejection", "likelihood_weighting"):
            raise ValueError(
                f"sampling_algorithm must be one of 'rejection' or 'likelihood_weighting'. Got '{sampling_algorithm}'."
            )

        if sampling_algorithm == "likelihood_weighting":
            if not isinstance(self.model, DiscreteBayesianNetwork):
                raise ValueError("Likelihood weighting is only supported for DiscreteBayesianNetwork models.")
            if virtual_evidence is not None:
                raise ValueError(
                    "virtual_evidence is not supported with likelihood_weighting. "
                    "Use sampling_algorithm='rejection' instead."
                )
            return self._query_likelihood_weighting(
                variables=variables,
                n_samples=n_samples,
                samples=samples,
                evidence=evidence,
                joint=joint,
                state_names=state_names,
                show_progress=show_progress,
                seed=seed,
            )

        # Step 1: If samples are not provided, generate samples for the query
        if samples is None:
            if isinstance(self.model, DiscreteBayesianNetwork):
                samples = self.model.simulate(
                    n_samples=n_samples,
                    evidence=evidence,
                    virtual_evidence=virtual_evidence,
                    rng=rng,
                    show_progress=show_progress,
                )
            elif isinstance(self.model, DynamicBayesianNetwork):
                if evidence is None:
                    evidence = dict()
                if virtual_evidence is None:
                    virtual_evidence = dict()

                max_time_slices = 0
                for var in variables:
                    if var[1] > max_time_slices:
                        max_time_slices = var[1]
                for var, state in evidence.items():
                    if var[1] > max_time_slices:
                        max_time_slices = var[1]
                for cpd in virtual_evidence:
                    if cpd.variable[1] > max_time_slices:
                        max_time_slices = cpd.variable[1]
                samples = self.model.simulate(
                    n_samples=n_samples,
                    n_time_slices=max_time_slices + 1,
                    evidence=evidence,
                    virtual_evidence=virtual_evidence,
                    show_progress=show_progress,
                    rng=rng,
                )

        # Step 2: If state_names is None, infer it from samples.
        if state_names is None:
            if isinstance(self.model, DiscreteBayesianNetwork):
                state_names = {var: list(samples.loc[:, var].unique()) for var in variables}
            elif isinstance(self.model, DynamicBayesianNetwork):
                state_names = {var: list(samples.loc[:, [var]].iloc[:, 0].unique()) for var in variables}

        # Step 3: Compute the distributions and return it.
        return self.get_distribution(samples, variables=variables, state_names=state_names, joint=joint)

    def _query_likelihood_weighting(
        self,
        variables,
        n_samples=int(1e4),
        samples=None,
        evidence=None,
        joint=True,
        state_names=None,
        show_progress=True,
        seed=None,
    ):
        """
        Internal method to perform inference using likelihood weighted sampling.
        Generates samples using the likelihood weighting algorithm (Koller & Friedman,
        Algorithm 12.2) and computes weighted distributions.

        Parameters
        ----------
        variables: list
            List of variables for which the probability distribution needs to be calculated.

        n_samples: int
            The number of samples to generate.

        samples: pd.DataFrame (default: None)
            If provided, uses these weighted samples (must contain a `_weight` column).

        evidence: dict (default: None)
            The observed values. A dict key, value pair of the form {var: state_name}.

        joint: boolean
            If joint=True, computes the joint distribution over `variables`.

        state_names: dict (default: None)
            A dict of state names for each variable in `variables`.

        show_progress: boolean (default: True)
            If True, shows a progress bar when generating samples.

        seed: int (default: None)
            Sets the seed for the random generators.

        Returns
        -------
        Probability distribution: pgmpy.factors.discrete.DiscreteFactor
            The queried probability distribution.
        """
        from pgmpy.sampling import BayesianModelSampling

        if samples is None:
            evidence_list = [(var, state) for var, state in evidence.items()] if evidence else []
            sampler = BayesianModelSampling(self.model)
            samples = sampler.likelihood_weighted_sample(
                evidence=evidence_list,
                size=n_samples,
                seed=seed,
                show_progress=show_progress,
            )

        if state_names is None:
            state_names = {var: list(samples.loc[:, var].unique()) for var in variables}

        return self.get_weighted_distribution(samples, variables=variables, state_names=state_names, joint=joint)

    @_rename_to_rng("seed")
    def map_query(
        self,
        variables,
        n_samples=int(1e4),
        samples=None,
        evidence=None,
        virtual_evidence=None,
        state_names=None,
        show_progress=True,
        seed=None,
        sampling_algorithm="rejection",
        rng: int | np.random.Generator | None = None,
    ):
        """
        Finds the most probable state in the joint distribution of variables. Calculates the
        result by generating samples and calculating most probable states based on the probabilities.

        Parameters
        ----------
        variables: list
            List of variables for which the probability distribution needs to be calculated.

        n_samples: int
            The number of samples to generate for computing the distributions. Higher `n_samples`
            results in more accurate results at the cost of more computation time.

        samples: pd.DataFrame (default: None)
            If provided, uses these samples to compute the distribution instead
            of generating samples. `samples` **must** conform with the provided
            `evidence` and `virtual_evidence`.

        evidence: dict (default: None)
            The observed values. A dict key, value pair of the form {var: state_name}.

        virtual_evidence: list (default: None)
            A list of pgmpy.factors.discrete.TabularCPD representing the virtual/soft
            evidence.

        state_names: dict (default: None)
            A dict of state names for each variable in `variables` in the form {variable_name: list of states}.
            If None, inferred from the data but is possible that the final distribution misses some states.

        show_progress: boolean (default: True)
            If True, shows a progress bar when generating samples.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        sampling_algorithm: str (default: 'rejection')
            The sampling algorithm to use. Options:
                - 'rejection': Uses rejection sampling via model.simulate(). Default and backwards-compatible.
                - 'likelihood_weighting': Uses likelihood weighted sampling which is more efficient
                  when evidence has low prior probability. Only supported for DiscreteBayesianNetwork.

        Returns
        -------
        MAP values: dict
            The most probable state of provided `variables` given the evidence.

        Examples
        --------
        >>> from pgmpy.example_models import load_model
        >>> from pgmpy.inference import ApproxInference
        >>> from pgmpy.factors.discrete import State, TabularCPD
        >>> model = load_model("bnlearn/alarm")
        >>> infer = ApproxInference(model)
        >>> print(infer.map_query(variables=["HISTORY", "CVP"]))
        {'HISTORY': 'FALSE', 'CVP': 'NORMAL'}
        >>> virtual_evidence_history = TabularCPD(
        ...     variable="HISTORY",
        ...     variable_card=2,
        ...     values=[[0.99], [0.01]],
        ...     state_names={"HISTORY": ["TRUE", "FALSE"]},
        ... )
        >>> evidence = {"CVP": "NORMAL"}
        >>> print(
        ...     infer.map_query(
        ...         variables=["HISTORY"],
        ...         evidence=evidence,
        ...         virtual_evidence=[virtual_evidence_history],
        ...     )
        ... )
        {'HISTORY': 'TRUE'}
        """
        final_distribution = self.query(
            variables,
            n_samples=n_samples,
            samples=samples,
            evidence=evidence,
            virtual_evidence=virtual_evidence,
            joint=True,
            state_names=state_names,
            show_progress=show_progress,
            seed=seed,
            sampling_algorithm=sampling_algorithm,
            rng=rng,
        )

        argmax = compat_fns.argmax(final_distribution.values)
        assignment = final_distribution.assignment([argmax])[0]

        map_query_results = {}
        for var_assignment in assignment:
            var, value = var_assignment
            map_query_results[var] = value

        return map_query_results
