import pytest

from pgmpy.base import ADMG, DAG, MAG, PDAG
from pgmpy.identification import Adjustment


@pytest.mark.parametrize(
    ("graph_class", "edge_list", "adjustment", "expected"),
    [
        # Expected values from dagitty 0.3.4, with each bidirected edge written as `<->` in a dagitty `dag`
        (ADMG, [("X", "Y", "->"), ("Z", "X", "->"), ("Z", "Y", "->")], ["Z"], True),
        (ADMG, [("X", "Y", "->"), ("Z", "X", "->"), ("Z", "Y", "->")], [], False),
        (ADMG, [("X", "Y", "->"), ("X", "Y", "<>")], [], False),
        (ADMG, [("X", "M", "->"), ("M", "Y", "->"), ("X", "Z", "<>"), ("Z", "Y", "->"), ("M", "W", "->")], ["Z"], True),
        (
            ADMG,
            [("X", "M", "->"), ("M", "Y", "->"), ("X", "Z", "<>"), ("Z", "Y", "->"), ("M", "W", "->")],
            ["Z", "W"],
            False,
        ),
        (
            ADMG,
            [("X", "M", "->"), ("M", "Y", "->"), ("X", "Z", "<>"), ("Z", "Y", "->"), ("M", "W", "->")],
            ["Z", "M"],
            False,
        ),
        (ADMG, [("X", "M", "->"), ("M", "Y", "->"), ("X", "Z", "<>"), ("Z", "Y", "->"), ("M", "W", "->")], [], False),
        (ADMG, [("X", "Y", "->"), ("X", "C", "<>"), ("C", "Y", "<>")], ["C"], False),
        (ADMG, [("X", "Y", "->"), ("X", "C", "<>"), ("C", "Y", "<>")], [], True),
        # Expected values from pcalg 2.7.11: gac(amat, x, y, z, type = "cpdag")
        (PDAG, [("X", "Z", "--"), ("Z", "Y", "--"), ("X", "Y", "--")], [], False),
        (PDAG, [("X", "Z", "--"), ("Z", "Y", "--"), ("X", "Y", "--")], ["Z"], False),
        (PDAG, [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")], ["A"], True),
        (PDAG, [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")], [], False),
        (PDAG, [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")], ["B"], False),
        (PDAG, [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("X", "W", "->"), ("Y", "W", "--")], [], True),
        (
            PDAG,
            [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("X", "W", "->"), ("Y", "W", "--")],
            ["W"],
            False,
        ),
        # Expected values from pcalg 2.7.11: gac(amat, x, y, z, type = "mag")
        (MAG, [("Z", "X", "<>"), ("Z", "Y", "->"), ("X", "Y", "->")], ["Z"], False),
        (MAG, [("Z", "X", "<>"), ("Z", "Y", "->"), ("X", "Y", "->")], [], False),
        (MAG, [("C", "X", "->"), ("X", "Y", "->")], [], True),
        (MAG, [("C", "V", "->"), ("V", "X", "<>"), ("V", "Y", "->"), ("X", "Y", "->")], ["V"], True),
        (MAG, [("C", "V", "->"), ("V", "X", "<>"), ("V", "Y", "->"), ("X", "Y", "->")], [], False),
    ],
)
def test_validate_admg_pdag_mag(graph_class, edge_list, adjustment, expected):
    graph = graph_class(edge_list=edge_list, roles={"exposures": "X", "outcomes": "Y", "adjustment": adjustment})
    assert Adjustment().validate(causal_graph=graph) is expected


@pytest.fixture
def dag_multiple_exposure_outcome():
    # Model example taken from "Constructing Separators and Adjustment Sets in
    # Ancestral Graphs" (UAI 2014).
    return DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={"exposures": {"x1", "x2"}, "outcomes": {"y1", "y2"}},
    )


@pytest.fixture
def dag_single_exposure_outcome():
    return DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={"exposures": "x1", "outcomes": "y1"},
    )


def test_proper_backdoor_graph(dag_single_exposure_outcome, dag_multiple_exposure_outcome):
    backdoor_dag = Adjustment(variant="minimal")._get_proper_backdoor_graph(dag_single_exposure_outcome)

    assert ("x1", "y1") not in backdoor_dag.edges()
    assert set(backdoor_dag.edges()) == {
        ("x1", "z1"),
        ("z1", "z2"),
        ("z2", "x2"),
        ("y2", "z2"),
    }

    backdoor_dag = Adjustment(variant="minimal")._get_proper_backdoor_graph(dag_multiple_exposure_outcome)

    assert set(backdoor_dag.edges()) == {
        ("x1", "z1"),
        ("z1", "z2"),
        ("z2", "x2"),
        ("y2", "z2"),
    }
    assert set(backdoor_dag.nodes()) == {"x1", "x2", "y1", "y2", "z1", "z2"}
    assert ("x1", "y1") not in backdoor_dag.edges()


def test_is_valid_adjustment_set():
    dag = DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={
            "exposures": {"x1", "x2"},
            "outcomes": {"y1", "y2"},
            "adjustment": {"z1", "z2"},
        },
    )
    assert Adjustment(variant="minimal").validate(dag)

    dag = DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={"exposures": "x1", "outcomes": "y1", "adjustment": {"z1", "z2"}},
    )
    assert Adjustment(variant="minimal").validate(dag)

    dag = DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={
            "exposures": {"x1", "x2"},
            "outcomes": {"y1", "y2"},
            "adjustment": {"z1"},
        },
    )
    assert not Adjustment(variant="minimal").validate(dag)

    dag = DAG(
        [("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")],
        roles={
            "exposures": {"x1", "x2"},
            "outcomes": {"y1", "y2"},
            "adjustment": {"z2"},
        },
    )
    assert not Adjustment(variant="minimal").validate(dag)

    dag = DAG(
        [("X", "Y"), ("Z", "X"), ("Z", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "adjustment": {"X", "Z"}},
    )
    with pytest.raises(ValueError, match=r"\['X'\] have both the `adjustment` and the `exposures` role"):
        Adjustment(variant="minimal").validate(dag)

    dag = DAG(
        [("Z", "X"), ("Z", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "adjustment": {"Y"}},
    )
    with pytest.raises(ValueError, match=r"\['Y'\] have both the `adjustment` and the `outcomes` role"):
        Adjustment(variant="minimal").validate(dag)


# Expected values from dagitty 0.3.4: isAdjustmentSet(g, adjustment, exposure = exposures, outcome = outcomes)
@pytest.mark.parametrize(
    ("edges", "exposures", "outcomes", "adjustment", "expected"),
    [
        ([("X", "M"), ("M", "Y")], ["X"], ["Y"], ["M"], False),
        ([("X", "Y"), ("X", "C"), ("Y", "C")], ["X"], ["Y"], ["C"], False),
        ([("A", "X"), ("A", "Y"), ("X", "M"), ("M", "Y")], ["X"], ["Y"], ["A", "M"], False),
        ([("A", "X"), ("A", "Y"), ("X", "M"), ("M", "Y")], ["X"], ["Y"], ["A"], True),
        ([("X", "Y"), ("X", "W"), ("U", "W"), ("U", "Y")], ["X"], ["Y"], ["W"], False),
        ([("X", "Y"), ("X", "W"), ("U", "W"), ("U", "Y")], ["X"], ["Y"], ["W", "U"], True),
        ([("X", "Y"), ("X", "W"), ("U", "W"), ("U", "Y")], ["X"], ["Y"], [], True),
        ([("x1", "w"), ("w", "x2"), ("x2", "y"), ("u", "w"), ("u", "y")], ["x1", "x2"], ["y"], ["w"], False),
        ([("x1", "w"), ("w", "x2"), ("x2", "y"), ("u", "w"), ("u", "y")], ["x1", "x2"], ["y"], ["w", "u"], True),
        ([("x1", "w"), ("w", "x2"), ("x2", "y"), ("u", "w"), ("u", "y")], ["x1", "x2"], ["y"], ["u"], True),
    ],
)
def test_validate_adjustment_criterion(edges, exposures, outcomes, adjustment, expected):
    dag = DAG(edges, roles={"exposures": exposures, "outcomes": outcomes, "adjustment": adjustment})
    assert Adjustment().validate(causal_graph=dag) is expected


def test_get_minimal_adjustment_set():
    # Without latent variables
    dag1 = DAG([("X", "Y"), ("Z", "X"), ("Z", "Y")], roles={"exposures": "X", "outcomes": "Y"})
    dag1_iden, success = Adjustment(variant="minimal").identify(dag1)
    assert success
    assert dag1_iden.get_role("adjustment") == ["Z"]

    # M graph
    dag2 = DAG(
        [("X", "Y"), ("Z1", "X"), ("Z1", "Z3"), ("Z2", "Z3"), ("Z2", "Y")],
        roles={"exposures": "X", "outcomes": "Y"},
    )
    dag2_iden, success = Adjustment(variant="minimal").identify(dag2)
    assert success
    assert dag2_iden.get_role("adjustment") == []

    # With latents
    dag_lat1 = DAG(
        [("X", "Y"), ("Z", "X"), ("Z", "Y")],
        latents={"Z"},
        roles={"exposures": "X", "outcomes": "Y"},
    )
    dag_lat1_iden, success = Adjustment(variant="minimal").identify(dag_lat1)
    assert not success
    assert dag_lat1_iden == dag_lat1

    # Pearl's Simpson machine
    dag_lat2 = DAG(
        [
            ("X", "Y"),
            ("Z1", "U"),
            ("U", "X"),
            ("Z1", "Z3"),
            ("Z3", "Y"),
            ("U", "Z2"),
            ("Z3", "Z2"),
        ],
        latents={"U"},
        roles={"exposures": "X", "outcomes": "Y"},
    )
    dag_lat2_iden, success = Adjustment(variant="minimal").identify(dag_lat2)
    assert success
    assert set(dag_lat2_iden.get_role("adjustment")) in ({"Z1"}, {"Z3"})


def test_minimal_adjustment_set_excludes_forbidden_nodes():
    # The mediator M d-separates X and Y in the proper backdoor graph, but it lies on the causal path X -> M -> Y.
    dag = DAG([("C", "X"), ("C", "M"), ("X", "M"), ("M", "Y")], roles={"exposures": "X", "outcomes": "Y"})
    dag_iden, success = Adjustment(variant="minimal").identify(dag)
    assert success
    assert dag_iden.get_role("adjustment") == ["C"]

    # With C latent, only the forbidden M could block X <- C -> M -> Y, so no adjustment set exists.
    dag_lat = DAG(
        [("C", "X"), ("C", "M"), ("X", "M"), ("M", "Y")],
        latents={"C"},
        roles={"exposures": "X", "outcomes": "Y"},
    )
    dag_lat_iden, success = Adjustment(variant="minimal").identify(dag_lat)
    assert not success
    assert dag_lat_iden == dag_lat

    # No set can block the edge from the outcome into the exposure.
    dag_reverse = DAG([("Y", "X")], roles={"exposures": "X", "outcomes": "Y"})
    _, success = Adjustment(variant="minimal").identify(dag_reverse)
    assert not success


# Expected sets from dagitty 0.3.4: adjustmentSets(g, "X", "Y", type = "minimal") and type = "all", with each graph
# written as a dagitty `dag` (bidirected edges as `<->`), `pdag` or `mag`
@pytest.mark.parametrize(
    ("graph_class", "edge_list", "minimal_set", "all_sets"),
    [
        (PDAG, [("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")], {"A"}, [{"A"}, {"A", "B"}]),
        (PDAG, [("X", "Z", "--"), ("Z", "Y", "--"), ("X", "Y", "--")], None, []),
        (ADMG, [("Z", "X", "->"), ("X", "Y", "->"), ("Z", "Y", "<>")], {"Z"}, [{"Z"}]),
        (ADMG, [("X", "Y", "->"), ("X", "Y", "<>")], None, []),
        (ADMG, [("X", "M", "->"), ("M", "Y", "->"), ("X", "Y", "<>")], None, []),
        (MAG, [("C", "V", "->"), ("V", "X", "<>"), ("V", "Y", "->"), ("X", "Y", "->")], {"V"}, [{"V"}, {"C", "V"}]),
        (MAG, [("Z", "X", "<>"), ("Z", "Y", "->"), ("X", "Y", "->")], None, []),
    ],
)
def test_identify_admg_pdag_mag(graph_class, edge_list, minimal_set, all_sets):
    graph = graph_class(edge_list=edge_list, roles={"exposures": "X", "outcomes": "Y"})

    adjusted_graph, success = Adjustment(variant="minimal").identify(graph)
    assert success is (minimal_set is not None)
    assert set(adjusted_graph.get_role("adjustment")) == (minimal_set or set())

    adjusted_graphs, success = Adjustment(variant="all").identify(graph)
    assert success is bool(all_sets)
    assert {frozenset(g.get_role("adjustment")) for g in adjusted_graphs} == {frozenset(s) for s in all_sets}


def test_all_adjustment_sets():
    # Expected sets from dagitty 0.3.4: adjustmentSets(g, exposures, outcomes, type = "all")
    dag = DAG([("Z", "X"), ("Z", "Y"), ("X", "Y"), ("Z", "W")], roles={"exposures": "X", "outcomes": "Y"})
    adjusted_graphs, success = Adjustment(variant="all").identify(dag)
    assert success
    assert {frozenset(g.get_role("adjustment")) for g in adjusted_graphs} == {frozenset({"Z"}), frozenset({"Z", "W"})}

    dag = DAG([("Z", "X"), ("Z", "Y"), ("X", "Y"), ("X2", "Y")], roles={"exposures": ["X", "X2"], "outcomes": "Y"})
    adjusted_graphs, success = Adjustment(variant="all").identify(dag)
    assert success
    assert {frozenset(g.get_role("adjustment")) for g in adjusted_graphs} == {frozenset({"Z"})}


class TestBackdoorPaths:
    """
    These tests are drawn from games presented in The Book of Why by Judea Pearl. See the Jupyter Notebook called
    Causal Games in the examples folder for further explanation about each of these.
    """

    def test_game1_bn(self):
        game1 = DAG(
            [("X", "A"), ("A", "Y"), ("A", "B")],
            roles={"exposures": "X", "outcomes": "Y"},
        )
        game1_adj, success = Adjustment(variant="minimal").identify(game1)
        assert success
        assert game1_adj.get_role_dict() == {"exposures": ["X"], "outcomes": ["Y"]}

    def test_game2_bn(self):
        game2 = DAG(
            [
                ("X", "E"),
                ("E", "Y"),
                ("A", "B"),
                ("A", "X"),
                ("B", "C"),
                ("D", "B"),
                ("D", "E"),
            ],
            roles={"exposures": "X", "outcomes": "Y"},
        )

        success = Adjustment(variant="all").validate(game2)
        assert success

        game2_adjs, success = Adjustment(variant="minimal").identify(game2)
        assert success
        assert game2_adjs.get_role_dict() == {"exposures": ["X"], "outcomes": ["Y"]}

    def test_game3_bn(self):
        game3 = DAG(
            [("X", "Y"), ("X", "A"), ("B", "A"), ("B", "Y"), ("B", "X")],
            roles={"exposures": "X", "outcomes": "Y"},
        )
        game3_adj, success = Adjustment(variant="minimal").identify(game3)
        assert success
        assert game3_adj.get_role_dict() == {
            "exposures": ["X"],
            "outcomes": ["Y"],
            "adjustment": ["B"],
        }

    def test_game4_bn(self):
        game4 = DAG(
            [("A", "X"), ("A", "B"), ("C", "B"), ("C", "Y"), ("X", "Y")],
            roles={"exposures": "X", "outcomes": "Y"},
        )
        game4_adj, success = Adjustment(variant="minimal").identify(game4)
        assert success
        assert game4_adj.get_role_dict() == {"exposures": ["X"], "outcomes": ["Y"]}

    def test_game5_bn(self):
        game5 = DAG(
            [("A", "X"), ("A", "B"), ("C", "B"), ("C", "Y"), ("X", "Y"), ("B", "X")],
            roles={"exposures": "X", "outcomes": "Y"},
        )
        game5_adj, success = Adjustment(variant="minimal").identify(game5)
        assert success
        assert game5_adj.get_role("adjustment") == ["C"] or set(game5_adj.get_role("adjustment")) == {"A", "B"}

        game5_adj_all, success = Adjustment(variant="all").identify(game5)
        assert success
        assert len(game5_adj_all) == 5
        potential_adjustment_sets = [
            {"C"},
            {"A", "B"},
            {"A", "C"},
            {"B", "C"},
            {"A", "B", "C"},
        ]
        for adj_model in game5_adj_all:
            assert set(adj_model.get_role("adjustment")) in potential_adjustment_sets

    def test_game6_bn(self):
        game6 = DAG(
            [
                ("X", "F"),
                ("C", "X"),
                ("A", "C"),
                ("A", "D"),
                ("B", "D"),
                ("B", "E"),
                ("D", "X"),
                ("D", "Y"),
                ("E", "Y"),
                ("F", "Y"),
            ],
            roles={"exposures": "X", "outcomes": "Y"},
        )
        game6_adj, success = Adjustment(variant="minimal").identify(game6)
        assert success
        adjustment_vars = game6_adj.get_role("adjustment")
        assert "D" in adjustment_vars
        assert "C" in adjustment_vars or "A" in adjustment_vars or "B" in adjustment_vars or "E" in adjustment_vars
