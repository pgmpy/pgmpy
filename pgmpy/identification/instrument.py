from collections.abc import Hashable
from typing import Literal

import networkx as nx

from pgmpy.base import ADMG, DAG
from pgmpy.identification import BaseGraphicalIdentification


class InstrumentalVariables(BaseGraphicalIdentification):
    """
    Given a causal graph, identifies instrumental variables for estimating causal effects.

    Given a causal graph with ``exposures`` and ``outcomes`` roles specified, this class identifies and validates
    unconditional and conditional instrumental variables (IVs) in DAGs and ADMGs, including latent-variable models
    with scaling indicators :footcite:t:`vanderzander_2015` and :footcite:t:`ankan_2023`.

    Parameters
    ----------
    variant : {'unconditional', 'conditional'}, default='unconditional'
        The variant of instrumental variable identification to use:

        - ``'unconditional'``: Identifies standard instrumental variables valid without conditioning and returns a
          single annotated graph with all valid instruments assigned the ``"instrument"`` role.
        - ``'conditional'``: Identifies ancestral instrumental variables valid conditional on a minimal observed
          conditioning set and returns a list of annotated graphs, each assigning ``"instrument"`` to one instrument
          and ``"conditioning"`` to its minimal separating set.

    effect_type : {'total', 'direct'}, default='total'
        Whether to identify instruments for the total causal effect or the direct causal edge from exposure to outcome:

        - ``'total'``: Removes all outgoing edges from exposure along causal paths to outcome (the proper backdoor
          graph) and, under ``variant='conditional'``, forbids conditioning on any intermediate node on causal paths
          between exposure and outcome.
        - ``'direct'``: Targets the direct edge ``exposure -> outcome`` and applies the latent-to-observed (L2O)
          transformation for latent variables.

    scaling_indicators : dict of {Hashable: Hashable}, optional
        A mapping from latent variable names to their observed scaling indicators (an observed child of the latent).
        If ``exposure`` or ``outcome`` is latent and omitted, an observed child is assigned deterministically (avoiding
        ``outcome`` as ``exposure``'s indicator and avoiding sharing the same indicator). Other latent variables are
        treated as unmeasured confounders unless explicitly supplied here; under ``effect_type='direct'``, supplying
        scaling indicators for additional latent parents of ``outcome`` applies the L2O substitution to those parents
        as well.

    Examples
    --------
    >>> from pgmpy.base import ADMG, DAG
    >>> from pgmpy.identification import InstrumentalVariables
    >>> dag = DAG(
    ...     ebunch=[("Z", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
    ...     roles={"exposures": "X", "outcomes": "Y"},
    ...     latents={"U"},
    ... )
    >>> identified_dag, is_identified = InstrumentalVariables().identify(dag)
    >>> is_identified
    True
    >>> identified_dag.get_role("instrument")
    ['Z']
    >>> InstrumentalVariables().validate(identified_dag)
    True

    Using an ADMG directly:

    >>> admg = ADMG(
    ...     edge_list=[("Z", "X", "->"), ("X", "Y", "->"), ("X", "Y", "<>")],
    ...     roles={"exposures": "X", "outcomes": "Y"},
    ... )
    >>> identified_admg, is_identified = InstrumentalVariables().identify(admg)
    >>> is_identified
    True
    >>> identified_admg.get_role("instrument")
    ['Z']

    Finding conditional instrumental variables:

    >>> cond_dag = DAG(
    ...     ebunch=[("I", "X"), ("X", "Y"), ("W", "I"), ("W", "Y"), ("U", "X"), ("U", "Y")],
    ...     roles={"exposures": "X", "outcomes": "Y"},
    ...     latents={"U"},
    ... )
    >>> graphs, is_identified = InstrumentalVariables(variant="conditional").identify(cond_dag)
    >>> is_identified
    True
    >>> graphs[0].get_role("instrument")
    ['I']
    >>> graphs[0].get_role("conditioning")
    ['W']
    >>> InstrumentalVariables(variant="conditional").validate(graphs[0])
    True

    References
    ----------
    - :footcite:t:`vanderzander_2015`
    - :footcite:t:`ankan_2023`
    """

    supported_graph_types = (DAG, ADMG)

    def __init__(
        self,
        variant: Literal["unconditional", "conditional"] = "unconditional",
        effect_type: Literal["total", "direct"] = "total",
        scaling_indicators: dict[Hashable, Hashable] | None = None,
    ) -> None:
        if variant not in ("unconditional", "conditional"):
            raise ValueError(f"variant must be one of: 'unconditional', 'conditional'. Got: {variant!r}")
        if effect_type not in ("total", "direct"):
            raise ValueError(f"effect_type must be one of: 'total', 'direct'. Got: {effect_type!r}")
        self.variant = variant
        self.effect_type = effect_type
        self.scaling_indicators = scaling_indicators

    @staticmethod
    def _to_working_dag(causal_graph: DAG | ADMG) -> DAG:
        """Convert an ADMG to its canonical DAG; pass a DAG through unchanged."""
        if isinstance(causal_graph, DAG):
            return causal_graph
        prefix = "_iv_U"
        str_nodes = [n for n in causal_graph.nodes() if isinstance(n, str)]
        while any(n.startswith(f"{prefix}_") for n in str_nodes):
            prefix = f"_{prefix}"
        return causal_graph.to_dag(latent_prefix=prefix)

    @staticmethod
    def _extract_exposure_outcome(causal_graph: DAG | ADMG) -> tuple[Hashable, Hashable]:
        """Extract and validate the single exposure and single outcome variable."""
        exposures = causal_graph.get_role("exposures")
        outcomes = causal_graph.get_role("outcomes")
        if len(exposures) != 1:
            raise ValueError(f"InstrumentalVariables supports only a single exposure. Got: {len(exposures)}")
        if len(outcomes) != 1:
            raise ValueError(f"InstrumentalVariables supports only a single outcome. Got: {len(outcomes)}")
        if exposures[0] == outcomes[0]:
            raise ValueError(f"Exposure and outcome must be distinct variables. Got: {exposures[0]!r}")
        return exposures[0], outcomes[0]

    def _resolve_scaling_indicators(self, dag: DAG, exposure: Hashable, outcome: Hashable) -> dict[Hashable, Hashable]:
        """Validate user-supplied scaling indicators and deterministically fill missing ones."""
        latents = set(dag.latents)
        observed = set(dag.observed)

        scaling: dict[Hashable, Hashable] = dict(self.scaling_indicators) if self.scaling_indicators is not None else {}
        for latent_var, indicator in scaling.items():
            if latent_var not in latents:
                raise ValueError(f"Scaling indicator key {latent_var!r} is not a latent variable in the graph.")
            if latent_var == exposure and indicator == outcome:
                raise ValueError(
                    f"{outcome!r} is the outcome variable and cannot be the scaling indicator for {exposure!r}. "
                    "Specify a different scaling indicator."
                )
            if indicator not in observed or not dag.has_edge(latent_var, indicator):
                raise ValueError(
                    f"Scaling indicator {indicator!r} for {latent_var!r} must be an observed child of {latent_var!r}."
                )

        # Only exposure and outcome require scaling indicators automatically; other latents are treated as
        # unmeasured confounders unless explicitly supplied in `scaling_indicators`.
        for node in (exposure, outcome):
            if node not in latents or node in scaling:
                continue
            candidates = sorted(
                child
                for child in dag.successors(node)
                if child in observed and not (node == exposure and child == outcome)
            )
            if node == outcome and exposure in scaling:
                non_colliding = [c for c in candidates if c != scaling[exposure]]
                if non_colliding:
                    candidates = non_colliding
            if candidates:
                scaling[node] = candidates[0]

        if exposure in latents and exposure not in scaling:
            raise ValueError(
                f"Latent exposure {exposure!r} has no valid observed child to serve as a scaling indicator."
            )
        if outcome in latents and outcome not in scaling:
            raise ValueError(f"Latent outcome {outcome!r} has no valid observed child to serve as a scaling indicator.")
        if exposure in latents and outcome in latents and scaling[exposure] == scaling[outcome]:
            raise ValueError(
                f"Latent exposure {exposure!r} and latent outcome {outcome!r} cannot share scaling indicator "
                f"{scaling[exposure]!r}."
            )

        return scaling

    def _transform_graph(
        self, dag: DAG, exposure: Hashable, outcome: Hashable
    ) -> tuple[DAG | None, Hashable | None, Hashable | None, set[Hashable]]:
        """Build the transformed graph where d-separation between Z and dependent_var characterizes IV validity."""
        latents = set(dag.latents)
        observed = set(dag.observed)

        def add_error_connections(target: Hashable, var: Hashable, latent_parent: Hashable | None = None) -> None:
            # Measurement/equation error of `var` enters the transformed equation for `target`.
            err: Hashable = (".err", var)
            while err in g:
                err = (".err", err)
            g.add_edge(err, var)
            g.add_edge(err, target)
            g.with_role("latents", [err], inplace=True)

            if latent_parent is not None:
                # L2O substitution expresses `latent_parent` via its scaling indicator `var` minus other parents.
                for p in dag.predecessors(var):
                    if p == latent_parent or p == target:
                        continue
                    if not nx.has_path(g, target, p):
                        g.add_edge(p, target)
                    else:
                        err_p: Hashable = (".err_parent", p, target)
                        while err_p in g:
                            err_p = (".err_parent", err_p)
                        g.add_edge(err_p, p)
                        g.add_edge(err_p, target)
                        g.with_role("latents", [err_p], inplace=True)

        if self.effect_type == "total":
            intermediates = (nx.descendants(dag, exposure) & nx.ancestors(dag, outcome)) - {exposure, outcome}
            causal_children = [v for v in dag.successors(exposure) if v == outcome or v in intermediates]
            if not causal_children:
                return None, None, None, set()

            scaling = self._resolve_scaling_indicators(dag, exposure, outcome)
            g = dag.copy()
            for v in causal_children:
                g.remove_edge(exposure, v)

            explanatory_var = scaling[exposure] if exposure in latents else exposure
            dependent_var = scaling[outcome] if outcome in latents else outcome
            if outcome in latents:
                add_error_connections(dependent_var, outcome)
            if exposure in latents:
                add_error_connections(dependent_var, explanatory_var, latent_parent=exposure)

            return g, explanatory_var, dependent_var, intermediates

        if not dag.has_edge(exposure, outcome):
            return None, None, None, set()

        scaling = self._resolve_scaling_indicators(dag, exposure, outcome)
        g = dag.copy()
        if exposure in observed and outcome in observed:
            g.remove_edge(exposure, outcome)
            return g, exposure, outcome, set()

        explanatory_var = scaling[exposure] if exposure in latents else exposure
        dependent_var = scaling[outcome] if outcome in latents else outcome

        if outcome in latents:
            add_error_connections(dependent_var, outcome)

        for parent_y in list(dag.predecessors(outcome)):
            if parent_y in observed:
                g.remove_edge(parent_y, outcome)
            elif parent_y in scaling and scaling[parent_y] != dependent_var:
                g.remove_edge(parent_y, outcome)
                add_error_connections(dependent_var, scaling[parent_y], latent_parent=parent_y)

        return g, explanatory_var, dependent_var, set()

    @staticmethod
    def _find_minimal_separator(dag: DAG, y: Hashable, z: Hashable, allowed: set[Hashable]) -> set[Hashable] | None:
        """Find a minimal d-separator between `y` and `z` drawn from `allowed`, or None if none exists."""
        anc = set(dag.get_ancestors([y, z]))
        moral = dag.subgraph(anc).copy().moralize()
        allowed_in_anc = allowed & anc

        # Pass 1: closest boundary around `y` restricted to `allowed`.
        visited = {y}
        stack = [y]
        s1: set[Hashable] = set()
        while stack:
            node = stack.pop()
            for nbr in moral.neighbors(node):
                if nbr in visited:
                    continue
                if nbr == z:
                    return None
                visited.add(nbr)
                if nbr in allowed_in_anc:
                    s1.add(nbr)
                else:
                    stack.append(nbr)

        # Pass 2: shrink `s1` to vertices reachable from `z` without crossing `s1` (guaranteed minimal).
        visited = {z}
        stack = [z]
        s2: set[Hashable] = set()
        while stack:
            node = stack.pop()
            for nbr in moral.neighbors(node):
                if nbr in visited:
                    continue
                visited.add(nbr)
                if nbr in s1:
                    s2.add(nbr)
                else:
                    stack.append(nbr)

        return s2

    def _identify(self, causal_graph: DAG | ADMG):
        exposure, outcome = self._extract_exposure_outcome(causal_graph)
        dag = self._to_working_dag(causal_graph)
        observed = set(dag.observed)

        transformed_graph, explanatory_var, dependent_var, intermediates = self._transform_graph(dag, exposure, outcome)
        if transformed_graph is None:
            return (causal_graph, False) if self.variant == "unconditional" else ([], False)

        excluded = {exposure, outcome, explanatory_var, dependent_var}

        if self.variant == "unconditional":
            d_connected_x = transformed_graph.active_trail_nodes([explanatory_var])[explanatory_var]
            d_connected_y = transformed_graph.active_trail_nodes([dependent_var])[dependent_var]
            ivs = (d_connected_x - d_connected_y - excluded) & observed
            if ivs:
                identified_graph = causal_graph.without_role("instrument", inplace=False).with_role(
                    "instrument", sorted(ivs), inplace=False
                )
                return identified_graph, True
            return causal_graph, False

        forbidden = excluded | nx.descendants(transformed_graph, dependent_var) | intermediates
        allowed = observed - forbidden
        annotated_graphs: list[DAG | ADMG] = []

        for z in sorted(observed - excluded):
            w = self._find_minimal_separator(transformed_graph, dependent_var, z, allowed - {z})
            if w is not None and transformed_graph.is_dconnected(z, explanatory_var, observed=w):
                graph_out = (
                    causal_graph.without_role("instrument", inplace=False)
                    .without_role("conditioning", inplace=False)
                    .with_role("instrument", [z], inplace=False)
                )
                if w:
                    graph_out = graph_out.with_role("conditioning", sorted(w), inplace=False)
                annotated_graphs.append(graph_out)

        return annotated_graphs, len(annotated_graphs) > 0

    def _validate(self, causal_graph: DAG | ADMG) -> bool:
        exposure, outcome = self._extract_exposure_outcome(causal_graph)
        instruments = causal_graph.get_role("instrument")
        if not instruments:
            return False

        dag = self._to_working_dag(causal_graph)
        observed = set(dag.observed)
        transformed_graph, explanatory_var, dependent_var, intermediates = self._transform_graph(dag, exposure, outcome)
        if transformed_graph is None:
            return False

        excluded = {exposure, outcome, explanatory_var, dependent_var}
        instrument_set = set(instruments)
        if not instrument_set.issubset(observed - excluded):
            return False

        if self.variant == "unconditional":
            conditioning: set[Hashable] = set()
        else:
            conditioning = set(causal_graph.get_role("conditioning"))
            forbidden = excluded | nx.descendants(transformed_graph, dependent_var) | intermediates | instrument_set
            if not conditioning.issubset(observed - forbidden):
                return False

        return all(
            not transformed_graph.is_dconnected(z, dependent_var, observed=conditioning)
            and transformed_graph.is_dconnected(z, explanatory_var, observed=conditioning)
            for z in instrument_set
        )
