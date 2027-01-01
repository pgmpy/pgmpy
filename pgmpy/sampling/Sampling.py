import itertools
from collections import namedtuple
from collections.abc import Hashable, Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from pgmpy import config
from pgmpy.models import DiscreteBayesianNetwork, DiscreteMarkovNetwork, MarkovChain
from pgmpy.sampling import BayesianModelInference, _return_samples
from pgmpy.utils import compat_fns
from pgmpy.utils._random import _rename_to_rng
from pgmpy.utils.mathext import sample_discrete, sample_discrete_maps

State = namedtuple("State", ["var", "state"])


class BayesianModelSampling(BayesianModelInference):
    """
    Class for sampling methods specific to Bayesian Models

    Parameters
    ----------
    model: instance of DiscreteBayesianNetwork
        model on which inference queries will be computed
    """

    def __init__(self, model):
        super().__init__(model)

    @_rename_to_rng("seed")
    def forward_sample(
        self,
        size=1,
        include_latents=False,
        rng: int | np.random.Generator | None = None,
        show_progress=True,
        partial_samples=None,
        n_jobs=-1,
    ):
        """
        Generates sample(s) from joint distribution of the Bayesian Network.

        Parameters
        ----------
        size: int
            size of sample to be generated

        include_latents: boolean
            Whether to include the latent variable values in the generated samples.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        show_progress: boolean
            Whether to show a progress bar of samples getting generated.

        partial_samples: pandas.DataFrame
            A pandas dataframe specifying samples on some of the variables in the model. If
            specified, the sampling procedure uses these sample values, instead of generating them.

        n_jobs: int (default: -1)
            The number of CPU cores to use. Default uses all cores.

        Returns
        -------
        sampled: pandas.DataFrame
            The generated samples

        Examples
        --------
        >>> from pgmpy.models import DiscreteBayesianNetwork
        >>> from pgmpy.factors.discrete import TabularCPD
        >>> from pgmpy.sampling import BayesianModelSampling
        >>> student = DiscreteBayesianNetwork([("diff", "grade"), ("intel", "grade")])
        >>> cpd_d = TabularCPD("diff", 2, [[0.6], [0.4]])
        >>> cpd_i = TabularCPD("intel", 2, [[0.7], [0.3]])
        >>> cpd_g = TabularCPD(
        ...     "grade",
        ...     3,
        ...     [[0.3, 0.05, 0.9, 0.5], [0.4, 0.25, 0.08, 0.3], [0.3, 0.7, 0.02, 0.2]],
        ...     ["intel", "diff"],
        ...     [2, 2],
        ... )
        >>> student.add_cpds(cpd_d, cpd_i, cpd_g)
        >>> inference = BayesianModelSampling(student)
        >>> inference.forward_sample(size=2, rng=42)
           diff  grade  intel
        0     1      2      1
        1     0      0      0
        """
        sampled = pd.DataFrame(columns=list(self.model.nodes()))

        if show_progress and config.SHOW_PROGRESS:
            pbar = tqdm(self.topological_order)
        else:
            pbar = self.topological_order

        rng = np.random.default_rng(rng)

        for node in pbar:
            if show_progress and config.SHOW_PROGRESS:
                pbar.set_description(f"Generating for node: {node}")
            # If values specified in partial_samples, use them. Else generate the values.
            if (partial_samples is not None) and (node in partial_samples.columns):
                sampled[node] = partial_samples.loc[:, node].values
            else:
                cpd = self.model.get_cpds(node)
                states = range(self.cardinality[node])
                evidence = cpd.variables[1:]
                if evidence:
                    evidence_values = np.vstack([sampled[i] for i in evidence])
                    unique, inverse = np.unique(evidence_values.T, axis=0, return_inverse=True)
                    unique = [tuple(u) for u in unique]
                    state_to_index, index_to_weight = self.pre_compute_reduce_maps(
                        variable=node, evidence=evidence, state_combinations=unique
                    )
                    if config.get_backend() == "numpy":
                        weight_index = np.array([state_to_index[u] for u in unique])[inverse]
                    else:
                        import torch

                        weight_index = torch.Tensor([state_to_index[u] for u in unique])[inverse]
                    sampled[node] = sample_discrete_maps(states, weight_index, index_to_weight, size, rng=rng)
                else:
                    weights = cpd.values
                    sampled[node] = sample_discrete(states, weights, size, rng=rng)

        samples_df = _return_samples(
            sampled,
            self.state_names_map,
            partial_samples.columns.tolist() if partial_samples is not None else [],
        )
        if not include_latents and any(latent in samples_df.columns for latent in self.model.latents):
            samples_df = samples_df.drop(self.model.latents, axis=1)
        return samples_df

    @_rename_to_rng("seed")
    def rejection_sample(
        self,
        evidence=[],
        size=1,
        include_latents=False,
        rng: int | np.random.Generator | None = None,
        show_progress=True,
        partial_samples=None,
    ):
        """
        Generates sample(s) from joint distribution of the Bayesian Network,
        given the evidence.

        Parameters
        ----------
        evidence: list of `pgmpy.factor.State` namedtuples
            None if no evidence

        size: int
            size of sample to be generated

        include_latents: boolean
            Whether to include the latent variable values in the generated samples.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        show_progress: boolean
            Whether to show a progress bar of samples getting generated.

        partial_samples: pandas.DataFrame
            A pandas dataframe specifying samples on some of the variables in the model. If
            specified, the sampling procedure uses these sample values, instead of generating them.

        Returns
        -------
        sampled: pandas.DataFrame
            The generated samples

        Examples
        --------
        >>> from pgmpy.models import DiscreteBayesianNetwork
        >>> from pgmpy.factors.discrete import TabularCPD
        >>> from pgmpy.factors.discrete import State
        >>> from pgmpy.sampling import BayesianModelSampling
        >>> student = DiscreteBayesianNetwork([("diff", "grade"), ("intel", "grade")])
        >>> cpd_d = TabularCPD("diff", 2, [[0.6], [0.4]])
        >>> cpd_i = TabularCPD("intel", 2, [[0.7], [0.3]])
        >>> cpd_g = TabularCPD(
        ...     "grade",
        ...     3,
        ...     [[0.3, 0.05, 0.9, 0.5], [0.4, 0.25, 0.08, 0.3], [0.3, 0.7, 0.02, 0.2]],
        ...     ["intel", "diff"],
        ...     [2, 2],
        ... )
        >>> student.add_cpds(cpd_d, cpd_i, cpd_g)
        >>> inference = BayesianModelSampling(student)
        >>> evidence = [State(var="diff", state=0)]
        >>> inference.rejection_sample(
        ...     evidence=evidence, size=2, rng=42
        ... )
           diff  grade  intel
        0     0      2      0
        1     0      0      1
        """
        rng = np.random.default_rng(rng)

        # If no evidence is given, it is equivalent to forward sampling.
        if len(evidence) == 0:
            return self.forward_sample(size=size, include_latents=include_latents, rng=rng)

        # Setup array to be returned
        sampled = pd.DataFrame()
        prob = 1
        i = 0

        # Do the sampling by generating samples from forward sampling and rejecting the
        # samples which do not match our evidence. Keep doing until we have enough
        # samples.
        if show_progress and config.SHOW_PROGRESS:
            pbar = tqdm(total=size)

        while i < size:
            _size = int(((size - i) / prob) * 1.5)

            # If partial_samples is specified, can only generate < partial_samples.shape[0] number of samples
            # at a time. For simplicity, just generate the same size as partial_samples.shape[0].
            if partial_samples is not None:
                _size = partial_samples.shape[0]

            _sampled = self.forward_sample(
                size=_size,
                include_latents=True,
                show_progress=False,
                partial_samples=partial_samples,
                rng=rng,
            )

            for var, state in evidence:
                _sampled = _sampled[_sampled[var] == state]

            prob = max(len(_sampled) / _size, 0.01)
            sampled = pd.concat([sampled, _sampled], axis=0, join="outer").iloc[:size, :]
            i += _sampled.shape[0]

            if show_progress and config.SHOW_PROGRESS:
                # Update at maximum to `size`
                comp = _sampled.shape[0] if i < size else size - (i - _sampled.shape[0])
                pbar.update(comp)

        if show_progress and config.SHOW_PROGRESS:
            pbar.close()

        sampled = sampled.reset_index(drop=True)
        if not include_latents:
            sampled = sampled.drop(self.model.latents, axis=1)
        return sampled

    @_rename_to_rng("seed")
    def likelihood_weighted_sample(
        self,
        evidence=[],
        size=1,
        include_latents=False,
        rng: int | np.random.Generator | None = None,
        show_progress=True,
        n_jobs=-1,
    ):
        """
        Generates weighted sample(s) from joint distribution of the Bayesian
        Network, that comply with the given evidence.
        'Probabilistic Graphical Model Principles and Techniques', Koller and
        Friedman, Algorithm 12.2 pp 493.

        Parameters
        ----------
        evidence: list of `pgmpy.factor.State` namedtuples
            None if no evidence

        size: int
            size of sample to be generated

        include_latents: boolean
            Whether to include the latent variable values in the generated samples.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        show_progress: boolean
            Whether to show a progress bar of samples getting generated.

        n_jobs: int (default: -1)
            The number of CPU cores to use. Default uses all cores.

        Returns
        -------
        sampled: A pandas.DataFrame
            The generated samples with corresponding weights

        Examples
        --------
        >>> from pgmpy.factors.discrete import State
        >>> from pgmpy.models import DiscreteBayesianNetwork
        >>> from pgmpy.factors.discrete import TabularCPD
        >>> from pgmpy.sampling import BayesianModelSampling
        >>> student = DiscreteBayesianNetwork([("diff", "grade"), ("intel", "grade")])
        >>> cpd_d = TabularCPD("diff", 2, [[0.6], [0.4]])
        >>> cpd_i = TabularCPD("intel", 2, [[0.7], [0.3]])
        >>> cpd_g = TabularCPD(
        ...     "grade",
        ...     3,
        ...     [[0.3, 0.05, 0.9, 0.5], [0.4, 0.25, 0.08, 0.3], [0.3, 0.7, 0.02, 0.2]],
        ...     ["intel", "diff"],
        ...     [2, 2],
        ... )
        >>> student.add_cpds(cpd_d, cpd_i, cpd_g)
        >>> inference = BayesianModelSampling(student)
        >>> evidence = [State("diff", 0)]
        >>> inference.likelihood_weighted_sample(
        ...     evidence=evidence, size=2, rng=42
        ... )
           diff  grade  intel  _weight
        0     0      0      1      0.6
        1     0      2      0      0.6
        """
        rng = np.random.default_rng(rng)

        # Convert evidence state names to number
        evidence = [(var, self.model.get_cpds(var).get_state_no(var, state)) for var, state in evidence]

        # Prepare the return dataframe
        sampled = pd.DataFrame(columns=list(self.model.nodes()))
        sampled["_weight"] = np.ones(size)
        evidence_dict = dict(evidence)

        if show_progress and config.SHOW_PROGRESS:
            pbar = tqdm(self.topological_order)
        else:
            pbar = self.topological_order

        # Do the sampling
        for node in pbar:
            if show_progress and config.SHOW_PROGRESS:
                pbar.set_description(f"Generating for node: {node}")

            cpd = self.model.get_cpds(node)
            states = range(self.cardinality[node])
            evidence = cpd.get_evidence()

            if evidence:
                evidence_values = np.vstack([sampled[i] for i in evidence])

                unique, inverse = np.unique(evidence_values.T, axis=0, return_inverse=True)
                unique = [tuple(u) for u in unique]
                state_to_index, index_to_weight = self.pre_compute_reduce_maps(
                    variable=node, evidence=evidence, state_combinations=unique
                )
                weight_index = np.array([state_to_index[tuple(u)] for u in unique])[inverse]

                if node in evidence_dict:
                    evidence_value = evidence_dict[node]
                    sampled[node] = evidence_value
                    sampled.loc[:, "_weight"] *= np.array(
                        list(
                            map(
                                lambda i: index_to_weight[weight_index[i]][evidence_value],
                                range(size),
                            )
                        )
                    )
                else:
                    sampled[node] = sample_discrete_maps(states, weight_index, index_to_weight, size, rng=rng)
            else:
                if node in evidence_dict:
                    sampled[node] = evidence_dict[node]
                    sampled.loc[:, "_weight"] *= np.array(
                        list(map(lambda _: cpd.values[evidence_dict[node]], range(size)))
                    )
                else:
                    sampled[node] = sample_discrete(states, cpd.values, size, rng=rng)

        # Postprocess the samples: Change state numbers to names, remove latents.
        samples_df = _return_samples(sampled, self.state_names_map)
        if not include_latents:
            samples_df = samples_df.drop(self.model.latents, axis=1)
        return samples_df


class GibbsSampling(MarkovChain):
    """
    Class for performing Gibbs sampling.

    Parameters
    ----------
    model: DiscreteBayesianNetwork or DiscreteMarkovNetwork
        Model from which variables are inherited and transition probabilities computed.

    Notes
    -----
    Each sweep updates one variable at a time. With deterministic relationships, the
    chain may be unable to reach every assignment consistent with the evidence.
    For example, if observing a child forces two binary parents to be equal, a chain
    starting at (0, 0) cannot reach (1, 1) by changing one parent at a time.

    Examples
    --------
    Initialization from a DiscreteBayesianNetwork object:

    >>> from pgmpy.factors.discrete import TabularCPD
    >>> from pgmpy.models import DiscreteBayesianNetwork
    >>> intel_cpd = TabularCPD("intel", 2, [[0.7], [0.3]])
    >>> sat_cpd = TabularCPD(
    ...     "sat", 2, [[0.95, 0.2], [0.05, 0.8]], evidence=["intel"], evidence_card=[2]
    ... )
    >>> student = DiscreteBayesianNetwork()
    >>> student.add_nodes_from(["intel", "sat"])
    >>> student.add_edge("intel", "sat")
    >>> student.add_cpds(intel_cpd, sat_cpd)
    >>> from pgmpy.sampling import GibbsSampling
    >>> gibbs_chain = GibbsSampling(student)
    >>> gibbs_chain.sample(size=3, rng=42)
       intel  sat
    0      0    1
    1      1    1
    2      1    0
    """

    def __init__(self, model=None):
        super().__init__()
        if isinstance(model, DiscreteBayesianNetwork):
            self._get_kernel_from_bayesian_model(model)
        elif isinstance(model, DiscreteMarkovNetwork):
            self._get_kernel_from_markov_model(model)

    def _get_kernel_from_bayesian_model(self, model):
        """
        Computes the Gibbs transition models from a Bayesian Network.
        'Probabilistic Graphical Model Principles and Techniques', Koller and
        Friedman, Section 12.3.3 pp 512-513.

        Parameters
        ----------
        model: DiscreteBayesianNetwork
            The model from which probabilities will be computed.
        """
        self.variables = np.array(model.nodes())
        self.latents = model.latents
        self.cardinalities = {var: model.get_cpds(var).variable_card for var in self.variables}

        self._build_kernels([cpd.to_factor() for cpd in model.cpds])

    def _get_kernel_from_markov_model(self, model):
        """
        Computes the Gibbs transition models from a Markov Network.
        'Probabilistic Graphical Model Principles and Techniques', Koller and
        Friedman, Section 12.3.3 pp 512-513.

        Parameters
        ----------
        model: DiscreteMarkovNetwork
            The model from which probabilities will be computed.
        """
        self.variables = np.array(model.nodes())
        self.latents = model.latents
        self.cardinalities = model.get_cardinality()
        self._build_kernels([factor.copy() for factor in model.get_factors()])

    def _build_kernels(self, factors) -> None:
        """Construct full conditionals indexed by the positions of the other variables' states."""
        # Step 1: Record hard constraints and combine likelihoods in log space.
        self._constraints = []
        for factor in factors:
            support = compat_fns.to_numpy(factor.values > 0)
            if not support.all():
                self._constraints.append((factor.scope(), support))
            with np.errstate(divide="ignore"):
                factor.values = compat_fns.get_compute_backend().log(factor.values)

        # Step 2: Index factor axes directly since integer state names can differ from positions.
        for var in self.variables:
            related = [factor for factor in factors if var in factor.scope()]
            log_joint = sum(related[1:], related[0])
            others = [v for v in self.variables if v != var]
            kernel = {}
            for values in itertools.product(*(range(self.cardinalities[v]) for v in others)):
                assignment = dict(zip(others, values))
                index = tuple(assignment.get(v, slice(None)) for v in log_joint.scope())
                log_weights = log_joint.values[index]
                maximum = log_weights.max()
                if maximum == -np.inf:
                    kernel[values] = compat_fns.exp(log_weights)
                else:
                    weights = compat_fns.exp(log_weights - maximum)
                    kernel[values] = weights / weights.sum()
            self.transition_models[var] = kernel

    def _validate_assignment(self, values: Mapping[Hashable, int], name: str) -> dict[Hashable, int]:
        """Validate assignments and convert boolean indices to integers before slicing factors."""
        indices = {}
        for var, value in values.items():
            if var not in self.cardinalities:
                raise ValueError(f"{name} contains unknown variable {var!r}.")
            if not isinstance(value, (int, np.integer, np.bool_)):
                raise TypeError(f"{name} for {var!r} must be an integer state index.")
            if not 0 <= value < self.cardinalities[var]:
                raise ValueError(f"{name} for {var!r} must be in [0, {self.cardinalities[var]}).")
            indices[var] = int(value)
        return indices

    def _find_completion(self, fixed: dict[Hashable, int]) -> dict[Hashable, int] | None:
        """Prune partial assignments as soon as a factor has no compatible positive entry."""
        for scope, support in self._constraints:
            index = tuple(fixed.get(var, slice(None)) for var in scope)
            if not support[index].any():
                return None

        # Variables outside the constrained factors can keep their current values.
        remaining = (var for scope, _ in self._constraints for var in scope if var not in fixed)
        var = next(remaining, None)
        if var is None:
            return fixed

        for value in range(self.cardinalities[var]):
            result = self._find_completion({**fixed, var: value})
            if result is not None:
                return result
        return None

    def _initialize_chain(
        self,
        start_state: Iterable[tuple[Hashable, int]] | Mapping[Hashable, int] | None,
        evidence: Mapping[Hashable, int] | None,
        rng: np.random.Generator,
    ) -> list[State]:
        """Prepare a separate state for each sampling call."""
        # Step 1: Validate observations and the explicit start before changing the chain.
        if evidence is None:
            evidence = {}
        if not isinstance(evidence, Mapping):
            raise TypeError("evidence must be a mapping of variables to state indices.")
        evidence = self._validate_assignment(evidence, "evidence")
        if start_state is not None:
            values = self._validate_assignment(dict(start_state), "start_state")
            if values.keys() != self.cardinalities.keys():
                raise ValueError("start_state must specify every variable.")
            if any(values[var] != value for var, value in evidence.items()):
                raise ValueError("start_state conflicts with evidence.")
        else:
            state = self.state[:] if self.state is not None else self._random_state(rng)
            if not evidence:
                return state
            values = dict(state)

        # Step 2: Keep the initial assignment when possible. Only repair implicit starts.
        values.update(evidence)
        if evidence and self._find_completion(values) is None:
            if start_state is not None:
                raise ValueError("The supplied start_state has zero probability.")
            completion = self._find_completion(dict(evidence))
            if completion is None:
                raise ValueError("The supplied evidence has zero probability.")
            values.update(completion)

        return [State(var, int(values[var])) for var in self.variables]

    def _gibbs_step(self, state: list[State], positions: list[int], rng: np.random.Generator) -> None:
        """Resample each unobserved variable conditional on the rest of the chain."""
        for i in positions:
            var = state[i].var
            other_st = tuple(st for v, st in state if var != v)
            next_st = sample_discrete(
                list(range(self.cardinalities[var])),
                self.transition_models[var][other_st],
                rng=rng,
            )[0]
            state[i] = State(var, next_st)

    @_rename_to_rng("seed")
    def sample(
        self,
        start_state: Iterable[tuple[Hashable, int]] | Mapping[Hashable, int] | None = None,
        size: int = 1,
        rng: int | np.random.Generator | None = None,
        include_latents: bool = False,
        *,
        evidence: Mapping[Hashable, int] | None = None,
    ) -> pd.DataFrame:
        """
        Sample from the Markov Chain.

        Parameters
        ----------
        start_state: dict or array-like iterable
            Complete initial assignment, which must agree with any evidence. If omitted, continue the previous
            chain or initialize a new one randomly.

        size: int
            Number of samples to be generated.

        rng: int | numpy.random.Generator | None (default: None)
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        include_latents: boolean
            Whether to include the latent variable values in the generated samples.

        evidence: mapping, optional
            Variables and their zero-based integer state indices to hold fixed throughout this call.
            The observations must have positive joint probability. If the current state becomes impossible
            after applying the observations, the sampler searches for a compatible initial assignment.
            An explicitly supplied start_state must already be compatible.

        Returns
        -------
        sampled: pandas.DataFrame
            The generated samples, including the initial state in the first row.

        Examples
        --------
        >>> from pgmpy.factors.discrete import DiscreteFactor
        >>> from pgmpy.sampling import GibbsSampling
        >>> from pgmpy.models import DiscreteMarkovNetwork
        >>> model = DiscreteMarkovNetwork([("A", "B"), ("C", "B")])
        >>> factor_ab = DiscreteFactor(["A", "B"], [2, 2], [1, 2, 3, 4])
        >>> factor_cb = DiscreteFactor(["C", "B"], [2, 2], [5, 6, 7, 8])
        >>> model.add_factors(factor_ab, factor_cb)
        >>> gibbs = GibbsSampling(model)
        >>> gibbs.sample(size=4, rng=42)
           A  B  C
        0  0  1  1
        1  1  1  0
        2  1  1  1
        3  0  1  0
        >>> samples = gibbs.sample(size=10, evidence={"B": 1}, rng=42)
        >>> bool((samples["B"] == 1).all())
        True
        """
        rng = np.random.default_rng(rng)
        state = self._initialize_chain(start_state, evidence, rng)
        positions = [i for i, (var, _) in enumerate(state) if not evidence or var not in evidence]

        types = [(str(var_name), "int") for var_name in self.variables]
        sampled = np.zeros(size, dtype=types).view(np.recarray)
        sampled[0] = tuple(st for var, st in state)
        for i in tqdm(range(size - 1)):
            self._gibbs_step(state, positions, rng)
            sampled[i + 1] = tuple(st for var, st in state)
        self.state = state

        samples_df = _return_samples(sampled)
        if not include_latents:
            samples_df = samples_df.drop(columns=[str(var) for var in self.latents])
        return samples_df

    @_rename_to_rng("seed")
    def generate_sample(
        self,
        start_state: Iterable[tuple[Hashable, int]] | Mapping[Hashable, int] | None = None,
        size: int = 1,
        include_latents: bool = False,
        rng: int | np.random.Generator | None = None,
        *,
        evidence: Mapping[Hashable, int] | None = None,
    ) -> Iterator[list[State]]:
        """
        Yield one state after each complete Gibbs sweep.

        Parameters
        ----------
        start_state: dict or array-like iterable
            Complete initial assignment, which must agree with any evidence. If omitted, continue the previous
            chain or initialize a new one randomly.
        size: int
            Number of samples to be generated.
        include_latents: boolean
            Whether to include the latent variable values in the generated samples.
        rng: int | np.random.Generator | None
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

            .. versionchanged:: 1.2.0
                Replaces ``seed``, which is deprecated and will be removed in v2.0. None no longer follows
                ``np.random.seed``.

        evidence: mapping, optional
            Variables and their zero-based integer state indices to hold fixed throughout this call.
            The observations must have positive joint probability. If the current state becomes impossible
            after applying the observations, the sampler searches for a compatible initial assignment.
            An explicitly supplied start_state must already be compatible.

        Yields
        ------
        List of State namedtuples, representing the assignment to all variables of the model.

        Examples
        --------
        >>> from pgmpy.factors.discrete import DiscreteFactor
        >>> from pgmpy.sampling import GibbsSampling
        >>> from pgmpy.models import DiscreteMarkovNetwork
        >>> model = DiscreteMarkovNetwork([("A", "B"), ("C", "B")])
        >>> factor_ab = DiscreteFactor(["A", "B"], [2, 2], [1, 2, 3, 4])
        >>> factor_cb = DiscreteFactor(["C", "B"], [2, 2], [5, 6, 7, 8])
        >>> model.add_factors(factor_ab, factor_cb)
        >>> gibbs = GibbsSampling(model)
        >>> gen = gibbs.generate_sample(size=2, rng=42)
        >>> [sample for sample in gen]  # doctest: +NORMALIZE_WHITESPACE
        [[State(var=np.str_('A'), state=np.int64(1)),
          State(var=np.str_('B'), state=np.int64(1)),
          State(var=np.str_('C'), state=np.int64(0))],
        [State(var=np.str_('A'), state=np.int64(1)),
         State(var=np.str_('B'), state=np.int64(1)),
         State(var=np.str_('C'), state=np.int64(1))]]
        >>> gen = gibbs.generate_sample(size=3, evidence={"B": 0}, rng=42)
        >>> all(dict(state)["B"] == 0 for state in gen)
        True
        """
        rng = np.random.default_rng(rng)
        state = self._initialize_chain(start_state, evidence, rng)
        positions = [i for i, (var, _) in enumerate(state) if not evidence or var not in evidence]

        for _ in range(size):
            self._gibbs_step(state, positions, rng)
            self.state = state
            if include_latents:
                yield self.state[:]
            else:
                yield [s for s in self.state if s.var not in self.latents]
