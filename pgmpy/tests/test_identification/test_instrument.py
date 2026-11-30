import networkx as nx
import pytest

from pgmpy.base import ADMG, DAG, PDAG
from pgmpy.identification import InstrumentalVariables
from pgmpy.inference import CausalInference
from pgmpy.models import SEMGraph
from pgmpy.prediction import NaiveIVRegressor


def _dag_from_edges_and_corr(edges, latents=(), err_corr=(), roles=None):
    all_edges = list(edges)
    latent_set = set(latents)
    for u, v in err_corr:
        cov = f"U_{'_'.join(sorted((u, v)))}"
        all_edges.extend([(cov, u), (cov, v)])
        latent_set.add(cov)
    dag = DAG(all_edges, roles=roles)
    if latent_set:
        dag.latents = latent_set
    return dag


@pytest.fixture
def canonical_iv_dag():
    return DAG(
        [("Z", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )


@pytest.fixture
def conditional_iv_dag():
    return DAG(
        [("I", "X"), ("X", "Y"), ("W", "I"), ("W", "Y"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )


@pytest.fixture
def demo_dag():
    return _dag_from_edges_and_corr(
        edges=[
            ("xi1", "x1"),
            ("xi1", "x2"),
            ("xi1", "x3"),
            ("xi1", "eta1"),
            ("eta1", "y1"),
            ("eta1", "y2"),
            ("eta1", "y3"),
            ("eta1", "y4"),
            ("eta1", "eta2"),
            ("xi1", "eta2"),
            ("eta2", "y5"),
            ("eta2", "y6"),
            ("eta2", "y7"),
            ("eta2", "y8"),
        ],
        latents=["xi1", "eta1", "eta2"],
        err_corr=[
            ("y1", "y5"),
            ("y2", "y6"),
            ("y2", "y4"),
            ("y3", "y7"),
            ("y4", "y8"),
            ("y6", "y8"),
        ],
    )


@pytest.fixture
def union_dag():
    return _dag_from_edges_and_corr(
        edges=[
            ("yrsmill", "unionsen"),
            ("age", "laboract"),
            ("age", "deferenc"),
            ("deferenc", "laboract"),
            ("deferenc", "unionsen"),
            ("laboract", "unionsen"),
        ],
        err_corr=[("yrsmill", "age")],
    )


@pytest.mark.parametrize(
    ("graph", "effect_type", "expected_ivs"),
    [
        (
            DAG(
                [("Z", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
            {"Z"},
        ),
        (
            DAG(
                [("Z1", "X"), ("Z2", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
            {"Z1", "Z2"},
        ),
        (
            ADMG([("Z", "X", "->"), ("X", "Y", "->"), ("X", "Y", "<>")], roles={"exposures": "X", "outcomes": "Y"}),
            "total",
            {"Z"},
        ),
        (
            ADMG(
                [("Z", "X", "->"), ("X", "Y", "->"), ("X", "Y", "<>"), ("_iv_U_X_Y", "Z", "->")],
                roles={"exposures": "X", "outcomes": "Y"},
            ),
            "total",
            {"Z", "_iv_U_X_Y"},
        ),
        (
            DAG([(0, 1), (1, 2), (3, 1), (3, 2)], roles={"exposures": [1], "outcomes": [2]}, latents={3}),
            "total",
            {0},
        ),
        (
            DAG(
                [("Z", "X"), ("X", "M"), ("M", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
            {"Z"},
        ),
        (
            DAG(
                [("Z", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y", "instrument": "U"},
                latents={"U"},
            ),
            "direct",
            {"Z"},
        ),
    ],
)
def test_unconditional_identify_and_validate(graph, effect_type, expected_ivs):
    identifier = InstrumentalVariables(variant="unconditional", effect_type=effect_type)
    identified, ok = identifier(graph)
    assert ok is True
    assert set(identified.get_role("instrument")) == expected_ivs
    assert identified.get_role("exposures") == graph.get_role("exposures")
    assert identified.get_role("outcomes") == graph.get_role("outcomes")
    assert identifier.validate(identified) is True


@pytest.mark.parametrize(
    ("graph", "effect_type"),
    [
        # No instrument
        (DAG([("X", "Y"), ("U", "X"), ("U", "Y")], roles={"exposures": "X", "outcomes": "Y"}, latents={"U"}), "total"),
        # Child of exposure X -> C is NOT a valid IV under confounding U -> X, U -> Y
        (
            DAG(
                [("X", "Y"), ("X", "C"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
        ),
        # Descendant of outcome Y -> D is NOT a valid IV
        (
            DAG(
                [("X", "Y"), ("Y", "D"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
        ),
        # Exclusion restriction violation Z -> Y
        (
            DAG(
                [("Z", "X"), ("X", "Y"), ("Z", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
        ),
        # Confounded instrument requires conditioning
        (
            DAG(
                [("I", "X"), ("X", "Y"), ("W", "I"), ("W", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "total",
        ),
        # No causal path between exposure and outcome
        (DAG([("Z", "X"), ("W", "Y")], roles={"exposures": "X", "outcomes": "Y"}), "total"),
        # Mediator-only graph under effect_type="direct"
        (
            DAG(
                [("Z", "X"), ("X", "M"), ("M", "Y"), ("U", "X"), ("U", "Y")],
                roles={"exposures": "X", "outcomes": "Y"},
                latents={"U"},
            ),
            "direct",
        ),
    ],
)
def test_unconditional_non_identifiable(graph, effect_type):
    identifier = InstrumentalVariables(variant="unconditional", effect_type=effect_type)
    result, ok = identifier.identify(graph)
    assert ok is False
    assert result.get_role("instrument") == []


def test_conditional_iv_graphs_and_counterexamples(conditional_iv_dag):
    # DAG conditional IV
    graphs, ok = InstrumentalVariables(variant="conditional").identify(conditional_iv_dag)
    assert ok is True
    assert [(g.get_role("instrument"), g.get_role("conditioning")) for g in graphs] == [(["I"], ["W"])]
    assert InstrumentalVariables(variant="conditional").validate(graphs[0]) is True

    # ADMG conditional IV (W <> Y)
    admg = ADMG(
        [("I", "X", "->"), ("X", "Y", "->"), ("W", "I", "->"), ("X", "Y", "<>"), ("W", "Y", "<>")],
        roles={"exposures": "X", "outcomes": "Y"},
    )
    admg_graphs, admg_ok = InstrumentalVariables(variant="conditional").identify(admg)
    assert admg_ok is True
    assert [(g.get_role("instrument"), g.get_role("conditioning")) for g in admg_graphs] == [(["I"], ["W"])]
    assert InstrumentalVariables(variant="conditional").validate(admg_graphs[0]) is True

    # Irrelevant parent A -> Y must NOT bloat conditioning set for unconditional IV Z
    dag_irrel = DAG(
        [("Z", "X"), ("X", "Y"), ("A", "Y"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "conditioning": "A"},
        latents={"U"},
    )
    irrel_graphs, irrel_ok = InstrumentalVariables(variant="conditional").identify(dag_irrel)
    assert irrel_ok is True
    assert [(g.get_role("instrument"), g.get_role("conditioning")) for g in irrel_graphs] == [(["Z"], [])]
    assert InstrumentalVariables(variant="conditional").validate(irrel_graphs[0]) is True

    # Multiple conditional IVs + mediator with separate confounder W under total effect
    multi_cond = DAG(
        [
            ("I1", "X"),
            ("W1", "I1"),
            ("W1", "Y"),
            ("I2", "X"),
            ("W2", "I2"),
            ("W2", "Y"),
            ("X", "Y"),
            ("X", "M"),
            ("M", "Y"),
            ("U", "X"),
            ("U", "Y"),
        ],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )
    multi_graphs, multi_ok = InstrumentalVariables(variant="conditional", effect_type="total").identify(multi_cond)
    assert multi_ok is True
    assert sorted((tuple(g.get_role("instrument")), tuple(g.get_role("conditioning"))) for g in multi_graphs) == [
        (("I1",), ("W1",)),
        (("I2",), ("W2",)),
    ]

    # Diamond in moralized ancestral graph (non-tree separator traversal)
    diamond = DAG(
        [
            ("I", "X"),
            ("X", "Y"),
            ("W1", "W2"),
            ("W1", "W3"),
            ("W2", "I"),
            ("W3", "I"),
            ("W2", "Y"),
            ("W3", "Y"),
            ("U", "X"),
            ("U", "Y"),
        ],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )
    dia_graphs, dia_ok = InstrumentalVariables(variant="conditional").identify(diamond)
    assert dia_ok is True
    assert [(g.get_role("instrument"), set(g.get_role("conditioning"))) for g in dia_graphs] == [(["I"], {"W2", "W3"})]

    # Inseparable / no causal path under conditional returns ([], False)
    unidentifiable = DAG(
        [("I", "X"), ("X", "Y"), ("U", "I"), ("U", "Y"), ("U", "X")],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )
    assert InstrumentalVariables(variant="conditional").identify(unidentifiable) == ([], False)
    no_path = DAG([("I", "X"), ("W", "Y")], roles={"exposures": "X", "outcomes": "Y"})
    assert InstrumentalVariables(variant="conditional").identify(no_path) == ([], False)


def test_total_vs_direct_effect_distinction(union_dag):
    # Mediator M lies on causal path X -> M -> Y and confounds I -> M -> Y: valid for direct, invalid for total.
    med_dag = DAG(
        [("I", "X"), ("X", "Y"), ("X", "M"), ("M", "Y"), ("I", "M")],
        roles={"exposures": "X", "outcomes": "Y"},
    )
    direct_graphs, direct_ok = InstrumentalVariables(variant="conditional", effect_type="direct").identify(med_dag)
    assert direct_ok is True
    assert [(g.get_role("instrument"), g.get_role("conditioning")) for g in direct_graphs] == [(["I"], ["M"])]
    assert InstrumentalVariables(variant="conditional", effect_type="total").identify(med_dag) == ([], False)

    # Union sentiment model (test_CausalInference regression):
    # deferenc -> unionsen: age requires conditioning on laboract (an intermediate on deferenc -> laboract -> unionsen).
    union_du = union_dag.with_role("exposures", "deferenc", inplace=False).with_role(
        "outcomes", "unionsen", inplace=False
    )
    du_direct, ok_du = InstrumentalVariables(variant="conditional", effect_type="direct").identify(union_du)
    assert ok_du is True
    assert [(g.get_role("instrument"), set(g.get_role("conditioning"))) for g in du_direct] == [
        (["age"], {"laboract", "yrsmill"})
    ]
    assert InstrumentalVariables(variant="conditional", effect_type="total").identify(union_du) == ([], False)

    # age -> laboract: yrsmill is unconditional total IV (via deferenc -> laboract),
    # and direct conditional IV given deferenc.
    union_al = union_dag.with_role("exposures", "age", inplace=False).with_role("outcomes", "laboract", inplace=False)
    al_total, ok_al_tot = InstrumentalVariables(variant="unconditional", effect_type="total").identify(union_al)
    assert ok_al_tot is True
    assert al_total.get_role("instrument") == ["yrsmill"]
    _, ok_al_dir = InstrumentalVariables(variant="unconditional", effect_type="direct").identify(union_al)
    assert ok_al_dir is False
    al_dir_cond, ok_al_dc = InstrumentalVariables(variant="conditional", effect_type="direct").identify(union_al)
    assert ok_al_dc is True
    assert [(g.get_role("instrument"), g.get_role("conditioning")) for g in al_dir_cond] == [
        (["yrsmill"], ["deferenc"])
    ]

    # yrsmill -> unionsen: valid conditional IV under both direct and total
    union_yu = union_dag.with_role("exposures", "yrsmill", inplace=False).with_role(
        "outcomes", "unionsen", inplace=False
    )
    yu_total, ok_yu = InstrumentalVariables(variant="conditional", effect_type="total").identify(union_yu)
    assert ok_yu is True
    assert [(g.get_role("instrument"), set(g.get_role("conditioning"))) for g in yu_total] == [
        (["age"], {"deferenc", "laboract"})
    ]


def test_validate_edge_cases(canonical_iv_dag):
    # Missing instrument role
    assert InstrumentalVariables().validate(canonical_iv_dag) is False

    # Missing causal path / direct edge
    no_path = DAG([("Z", "X"), ("W", "Y")], roles={"exposures": "X", "outcomes": "Y", "instrument": "Z"})
    assert InstrumentalVariables().validate(no_path) is False

    # Excluded / latent variable assigned as instrument
    assert InstrumentalVariables().validate(canonical_iv_dag.with_role("instrument", "U", inplace=False)) is False
    assert InstrumentalVariables().validate(canonical_iv_dag.with_role("instrument", "X", inplace=False)) is False

    # Mixed valid and invalid instrument (child of X) -> must return False (all, not any)
    with_child = canonical_iv_dag.copy()
    with_child.add_edge("X", "C")
    assert InstrumentalVariables().validate(with_child.with_role("instrument", ["Z", "C"], inplace=False)) is False

    # Non-nearest valid conditioning set: both W1 and W2 valid for W1 -> W2 -> Y, W1 -> I -> X -> Y
    chain_cond = DAG(
        [("I", "X"), ("X", "Y"), ("W1", "W2"), ("W2", "Y"), ("W1", "I"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "instrument": "I"},
        latents={"U"},
    )
    assert InstrumentalVariables(variant="conditional").validate(
        chain_cond.with_role("conditioning", "W1", inplace=False)
    )
    assert InstrumentalVariables(variant="conditional").validate(
        chain_cond.with_role("conditioning", "W2", inplace=False)
    )

    # Forbidden conditioning sets: descendant of Y, latent, instrument, or intermediate under total
    desc_y = DAG(
        [("I", "X"), ("X", "Y"), ("Y", "D"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "instrument": "I", "conditioning": "D"},
        latents={"U"},
    )
    assert InstrumentalVariables(variant="conditional").validate(desc_y) is False
    assert (
        InstrumentalVariables(variant="conditional").validate(
            canonical_iv_dag.with_role("instrument", "Z", inplace=False).with_role("conditioning", "U", inplace=False)
        )
        is False
    )
    med = DAG(
        [("I", "X"), ("X", "Y"), ("X", "M"), ("M", "Y"), ("I", "M")],
        roles={"exposures": "X", "outcomes": "Y", "instrument": "I", "conditioning": "M"},
    )
    assert InstrumentalVariables(variant="conditional", effect_type="total").validate(med) is False
    assert InstrumentalVariables(variant="conditional", effect_type="direct").validate(med) is True


@pytest.mark.parametrize(
    ("exposure", "outcome", "expected"),
    [
        ("eta1", "y2", {"x1", "x2", "x3", "y3", "y7", "y8"}),
        ("eta1", "y3", {"x1", "x2", "x3", "y2", "y4", "y6", "y8"}),
        ("eta1", "y4", {"x1", "x2", "x3", "y3", "y6", "y7"}),
        ("eta2", "y6", {"x1", "x2", "x3", "y3", "y4", "y7"}),
        ("eta2", "y7", {"x1", "x2", "x3", "y2", "y4", "y6", "y8"}),
        ("eta2", "y8", {"x1", "x2", "x3", "y2", "y3", "y7"}),
        ("xi1", "x2", {"x3", "y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8"}),
        ("xi1", "x3", {"x2", "y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8"}),
        ("xi1", "eta1", {"x2", "x3"}),
        ("xi1", "eta2", {"x2", "x3", "y2", "y3", "y4"}),
        ("eta1", "eta2", {"x2", "x3", "y2", "y3", "y4"}),
    ],
)
def test_latent_sem_demo_direct(demo_dag, exposure, outcome, expected):
    scale = {"eta1": "y1", "eta2": "y5", "xi1": "x1"}
    dag = demo_dag.with_role("exposures", exposure, inplace=False).with_role("outcomes", outcome, inplace=False)
    identified, ok = InstrumentalVariables(effect_type="direct", scaling_indicators=scale).identify(dag)
    assert ok is True
    assert set(identified.get_role("instrument")) == expected


def test_latent_sem_l2o_total_and_edge_cases(demo_dag):
    scale = {"eta1": "y1", "eta2": "y5", "xi1": "x1"}

    # Under total effect xi1 -> eta2, y2/y3/y4 carry zeta_eta1 and are invalid; only {x2, x3} remain valid.
    dag_tot = demo_dag.with_role("exposures", "xi1", inplace=False).with_role("outcomes", "eta2", inplace=False)
    id_tot, ok_tot = InstrumentalVariables(effect_type="total", scaling_indicators=scale).identify(dag_tot)
    assert ok_tot is True
    assert set(id_tot.get_role("instrument")) == {"x2", "x3"}

    # Custom SEM (test_CausalInference regression): y1 -> eta1 correctly excludes y5 (a descendant of y1 with U_y1_y2)!
    custom = _dag_from_edges_and_corr(
        edges=[
            ("xi1", "eta1"),
            ("xi1", "y1"),
            ("xi1", "y4"),
            ("xi1", "x1"),
            ("xi1", "x2"),
            ("y4", "y1"),
            ("y1", "eta2"),
            ("eta2", "y5"),
            ("y1", "eta1"),
            ("eta1", "y2"),
            ("eta1", "y3"),
        ],
        latents=["xi1", "eta1", "eta2"],
        err_corr=[("y1", "y2"), ("y2", "y3")],
        roles={"exposures": "y1", "outcomes": "eta1"},
    )
    id_custom, ok_custom = InstrumentalVariables(
        effect_type="direct", scaling_indicators={"eta1": "y2", "eta2": "y5", "xi1": "x1"}
    ).identify(custom)
    assert ok_custom is True
    assert set(id_custom.get_role("instrument")) == {"x2", "y4"}

    # Child of scaling indicator (x1 -> w) is contaminated by eps_x1 and must not be returned as an IV.
    child_ind = DAG(
        [("xi1", "x1"), ("x1", "w"), ("xi1", "x2"), ("xi1", "eta1"), ("eta1", "y1")],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1"},
    )
    id_child_ind, ok_ci = InstrumentalVariables(
        effect_type="direct", scaling_indicators={"xi1": "x1", "eta1": "y1"}
    ).identify(child_ind)
    assert ok_ci is True
    assert set(id_child_ind.get_role("instrument")) == {"x2"}

    # Auto-assignment for latent exposure avoids observed outcome ('Y' < 'x1' alphabetically)
    avoid_out = DAG(
        [("xi1", "Y"), ("xi1", "x1"), ("xi1", "x2")],
        roles={"exposures": "xi1", "outcomes": "Y"},
        latents={"xi1"},
    )
    id_avoid, ok_avoid = InstrumentalVariables().identify(avoid_out)
    assert ok_avoid is True
    assert set(id_avoid.get_role("instrument")) == {"x2"}

    # Partial scaling_indicators is not mutated, and missing outcome indicator is auto-assigned
    user_scale = {"xi1": "x1"}
    auto_dag = DAG(
        [("xi1", "x1"), ("xi1", "x2"), ("xi1", "eta1"), ("eta1", "y1"), ("eta1", "y2")],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1"},
    )
    id_auto, ok_auto = InstrumentalVariables(effect_type="total", scaling_indicators=user_scale).identify(auto_dag)
    assert user_scale == {"xi1": "x1"}
    assert ok_auto is True
    assert set(id_auto.get_role("instrument")) == {"x2"}

    # Auto-assignment when outcome only shares exposure indicator + non-colliding second indicator
    shared_pref = DAG(
        [("xi1", "m"), ("xi1", "x2"), ("xi1", "eta1"), ("eta1", "m"), ("eta1", "y2")],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1"},
    )
    id_pref, ok_pref = InstrumentalVariables(effect_type="direct").identify(shared_pref)
    assert ok_pref is True
    assert set(id_pref.get_role("instrument")) == {"x2"}

    # Pure unmeasured latent confounder U -> xi1, U -> eta1 + cycle guard in L2O + existing .err node.
    # Child x2 is invalidated by U (x2 <- xi1 <- U -> eta1 -> y1), while upstream Z -> xi1 is valid!
    l2o_cycle = DAG(
        [
            ("Z", "xi1"),
            ("xi1", "x1"),
            ("xi1", "x2"),
            ("xi1", "eta1"),
            ("eta1", "y1"),
            ("y1", "p"),
            ("p", "x1"),
            ("U", "xi1"),
            ("U", "eta1"),
            ((".err", "eta1"), "z_extra"),
        ],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1", "U", (".err", "eta1")},
    )
    id_cyc, ok_cyc = InstrumentalVariables(
        effect_type="total", scaling_indicators={"xi1": "x1", "eta1": "y1"}
    ).identify(l2o_cycle)
    assert ok_cyc is True
    assert set(id_cyc.get_role("instrument")) == {"Z"}
    assert nx.is_directed_acyclic_graph(id_cyc)

    # Pure unmeasured confounder under direct mode stays attached to outcome
    unmeas_direct = DAG(
        [("Z", "xi1"), ("xi1", "x1"), ("xi1", "x2"), ("xi1", "eta1"), ("eta1", "y1"), ("U", "xi1"), ("U", "eta1")],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1", "U"},
    )
    id_ud, ok_ud = InstrumentalVariables(effect_type="direct", scaling_indicators={"xi1": "x1", "eta1": "y1"}).identify(
        unmeas_direct
    )
    assert ok_ud is True
    assert set(id_ud.get_role("instrument")) == {"Z"}


def test_errors_and_scaling_validation(canonical_iv_dag):
    with pytest.raises(ValueError, match="variant must be one of"):
        InstrumentalVariables(variant="total-conditional")
    with pytest.raises(ValueError, match="effect_type must be one of"):
        InstrumentalVariables(effect_type="indirect")
    with pytest.raises(ValueError, match="must be an instance of"):
        InstrumentalVariables().identify(
            PDAG([("Z", "X", "->"), ("X", "Y", "->")], roles={"exposures": "X", "outcomes": "Y"})
        )

    with pytest.raises(ValueError, match="single exposure"):
        InstrumentalVariables().identify(
            DAG([("X1", "Y"), ("X2", "Y")], roles={"exposures": {"X1", "X2"}, "outcomes": "Y"})
        )
    with pytest.raises(ValueError, match="single outcome"):
        InstrumentalVariables().identify(
            DAG([("X", "Y1"), ("X", "Y2")], roles={"exposures": "X", "outcomes": {"Y1", "Y2"}})
        )
    with pytest.raises(ValueError, match="distinct variables"):
        InstrumentalVariables().identify(DAG([("Z", "X")], roles={"exposures": "X", "outcomes": "X"}))

    # Scaling indicator error cases
    with pytest.raises(ValueError, match="not a latent variable"):
        InstrumentalVariables(scaling_indicators={"Z": "X"}).identify(canonical_iv_dag)

    lat_exp = DAG(
        [("xi1", "Y"), ("xi1", "x1")],
        roles={"exposures": "xi1", "outcomes": "Y"},
        latents={"xi1"},
    )
    with pytest.raises(ValueError, match="cannot be the scaling indicator"):
        InstrumentalVariables(scaling_indicators={"xi1": "Y"}).identify(lat_exp)
    with pytest.raises(ValueError, match="must be an observed child"):
        InstrumentalVariables(scaling_indicators={"xi1": "xi1"}).identify(lat_exp)

    no_child_exp = DAG([("xi1", "Y")], roles={"exposures": "xi1", "outcomes": "Y"}, latents={"xi1"})
    with pytest.raises(ValueError, match="no valid observed child"):
        InstrumentalVariables().identify(no_child_exp)

    no_child_out = DAG([("X", "eta1")], roles={"exposures": "X", "outcomes": "eta1"}, latents={"eta1"})
    with pytest.raises(ValueError, match="no valid observed child"):
        InstrumentalVariables().identify(no_child_out)

    shared_only = DAG(
        [("xi1", "eta1"), ("xi1", "m"), ("eta1", "m")],
        roles={"exposures": "xi1", "outcomes": "eta1"},
        latents={"xi1", "eta1"},
    )
    with pytest.raises(ValueError, match="cannot share scaling indicator"):
        InstrumentalVariables().identify(shared_only)


def test_integration_with_naive_iv_regressor():
    lgbn = DAG.from_dagitty(
        "dag { Z1 -> X [beta=0.5] Z2 -> X [beta=0.4] X -> Y [beta=0.8] U -> X [beta=0.5] U -> Y [beta=0.5] }"
    )
    df = lgbn.simulate(n_samples=200, rng=42)
    graph = DAG(
        [("Z1", "X"), ("Z2", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")],
        roles={"exposures": "X", "outcomes": "Y"},
        latents={"U"},
    )
    identified_dag, ok = InstrumentalVariables().identify(graph)
    assert ok is True
    assert set(identified_dag.get_role("instrument")) == {"Z1", "Z2"}

    model = NaiveIVRegressor(causal_graph=identified_dag).fit(df[["X", "Z1", "Z2"]], df["Y"])
    preds = model.predict(df[["X", "Z1", "Z2"]])
    assert preds.shape == (200,)


def test_causal_inference_iv_deprecations():
    sem1 = SEMGraph(ebunch=[("I", "X"), ("X", "Y")], latents=[], err_corr=[("X", "Y")])
    ci1 = CausalInference(sem1)
    with pytest.warns(FutureWarning, match=r"CausalInference\.get_ivs"):
        assert ci1.get_ivs("X", "Y") == {"I"}

    sem2 = SEMGraph(ebunch=[("I", "X"), ("X", "Y"), ("W", "I")], latents=[], err_corr=[("W", "Y")])
    ci2 = CausalInference(sem2)
    with pytest.warns(FutureWarning, match=r"CausalInference\.get_conditional_ivs"):
        assert ci2.get_conditional_ivs("X", "Y") == [("I", {"W"})]

    sem3 = SEMGraph(ebunch=[("I", "X"), ("X", "Y"), ("X", "M"), ("M", "Y"), ("I", "M")], latents=[])
    ci3 = CausalInference(sem3)
    with pytest.warns(FutureWarning, match=r"CausalInference\.get_total_conditional_ivs"):
        assert ci3.get_total_conditional_ivs("X", "Y") == []
