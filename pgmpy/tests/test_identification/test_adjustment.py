import pytest

from pgmpy.base import ADMG, DAG, MAG, PDAG
from pgmpy.identification import Adjustment


@pytest.mark.parametrize(
    ("graph", "exposures", "outcomes", "valid_sets", "invalid_sets"),
    [
        # Expected values from dagitty 0.3.4: isAdjustmentSet(g, adjustment, exposure = exposures, outcome = outcomes)
        (DAG(ebunch=[("X", "M"), ("M", "Y")]), ["X"], ["Y"], [], [{"M"}]),
        (DAG(ebunch=[("X", "Y"), ("X", "C"), ("Y", "C")]), ["X"], ["Y"], [], [{"C"}]),
        (DAG(ebunch=[("A", "X"), ("A", "Y"), ("X", "M"), ("M", "Y")]), ["X"], ["Y"], [{"A"}], [{"A", "M"}]),
        (DAG(ebunch=[("X", "Y"), ("X", "W"), ("U", "W"), ("U", "Y")]), ["X"], ["Y"], [set(), {"U", "W"}], [{"W"}]),
        (
            DAG(ebunch=[("x1", "w"), ("w", "x2"), ("x2", "y"), ("u", "w"), ("u", "y")]),
            ["x1", "x2"],
            ["y"],
            [{"u"}, {"u", "w"}],
            [{"w"}],
        ),
        (
            DAG(ebunch=[("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")]),
            ["x1", "x2"],
            ["y1", "y2"],
            [{"z1", "z2"}],
            [{"z1"}, {"z2"}],
        ),
        (
            DAG(ebunch=[("x1", "y1"), ("x1", "z1"), ("z1", "z2"), ("z2", "x2"), ("y2", "z2")]),
            ["x1"],
            ["y1"],
            [{"z1", "z2"}],
            [],
        ),
        # Expected values from dagitty 0.3.4, with each bidirected edge written as `<->` in a dagitty `dag`
        (ADMG(edge_list=[("X", "Y", "->"), ("Z", "X", "->"), ("Z", "Y", "->")]), ["X"], ["Y"], [{"Z"}], [set()]),
        (ADMG(edge_list=[("X", "Y", "->"), ("X", "Y", "<>")]), ["X"], ["Y"], [], [set()]),
        (
            ADMG(edge_list=[("X", "M", "->"), ("M", "Y", "->"), ("X", "Z", "<>"), ("Z", "Y", "->"), ("M", "W", "->")]),
            ["X"],
            ["Y"],
            [{"Z"}],
            [set(), {"M", "Z"}, {"W", "Z"}],
        ),
        (ADMG(edge_list=[("X", "Y", "->"), ("X", "C", "<>"), ("C", "Y", "<>")]), ["X"], ["Y"], [set()], [{"C"}]),
        # Expected values from pcalg 2.7.11: gac(amat, x, y, z, type = "cpdag")
        (PDAG(edge_list=[("X", "Z", "--"), ("Z", "Y", "--"), ("X", "Y", "--")]), ["X"], ["Y"], [], [set(), {"Z"}]),
        (
            PDAG(edge_list=[("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")]),
            ["X"],
            ["Y"],
            [{"A"}],
            [set(), {"B"}],
        ),
        (
            PDAG(edge_list=[("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("X", "W", "->"), ("Y", "W", "--")]),
            ["X"],
            ["Y"],
            [set()],
            [{"W"}],
        ),
        # Expected values from pcalg 2.7.11: gac(amat, x, y, z, type = "mag")
        (MAG(edge_list=[("Z", "X", "<>"), ("Z", "Y", "->"), ("X", "Y", "->")]), ["X"], ["Y"], [], [set(), {"Z"}]),
        (MAG(edge_list=[("C", "X", "->"), ("X", "Y", "->")]), ["X"], ["Y"], [set()], []),
        (
            MAG(edge_list=[("C", "V", "->"), ("V", "X", "<>"), ("V", "Y", "->"), ("X", "Y", "->")]),
            ["X"],
            ["Y"],
            [{"V"}],
            [set()],
        ),
    ],
)
def test_validate(graph, exposures, outcomes, valid_sets, invalid_sets):
    graph = graph.with_role(role="exposures", variables=exposures).with_role(role="outcomes", variables=outcomes)
    for adjustment in valid_sets:
        assert Adjustment().validate(causal_graph=graph.with_role(role="adjustment", variables=adjustment)) is True
    for adjustment in invalid_sets:
        assert Adjustment().validate(causal_graph=graph.with_role(role="adjustment", variables=adjustment)) is False


def test_validate_overlapping_roles():
    dag = DAG(ebunch=[("X", "Y"), ("Z", "X"), ("Z", "Y")], roles={"exposures": "X", "outcomes": "Y", "adjustment": "X"})
    with pytest.raises(ValueError, match=r"\['X'\] have both the `adjustment` and the `exposures` role"):
        Adjustment().validate(causal_graph=dag)

    dag = DAG(ebunch=[("Z", "X"), ("Z", "Y")], roles={"exposures": "X", "outcomes": "Y", "adjustment": "Y"})
    with pytest.raises(ValueError, match=r"\['Y'\] have both the `adjustment` and the `outcomes` role"):
        Adjustment().validate(causal_graph=dag)


@pytest.mark.parametrize(
    ("graph", "exposures", "minimal_sets", "all_sets"),
    [
        # Expected sets from dagitty 0.3.4: adjustmentSets(g, exposures, "Y", type = "minimal") and type = "all",
        # leaving out the sets with latents that type = "all" also lists
        (DAG(ebunch=[("X", "Y"), ("Z", "X"), ("Z", "Y")]), ["X"], [{"Z"}], [{"Z"}]),
        (
            DAG(ebunch=[("X", "Y"), ("Z1", "X"), ("Z1", "Z3"), ("Z2", "Z3"), ("Z2", "Y")]),
            ["X"],
            [set()],
            [set(), {"Z1"}, {"Z2"}, {"Z1", "Z2"}, {"Z1", "Z3"}, {"Z2", "Z3"}, {"Z1", "Z2", "Z3"}],
        ),
        (DAG(ebunch=[("X", "Y"), ("Z", "X"), ("Z", "Y")], latents={"Z"}), ["X"], [], []),
        (
            DAG(
                ebunch=[("X", "Y"), ("Z1", "U"), ("U", "X"), ("Z1", "Z3"), ("Z3", "Y"), ("U", "Z2"), ("Z3", "Z2")],
                latents={"U"},
            ),
            ["X"],
            [{"Z1"}, {"Z3"}],
            [{"Z1"}, {"Z3"}, {"Z1", "Z3"}, {"Z2", "Z3"}, {"Z1", "Z2", "Z3"}],
        ),
        (DAG(ebunch=[("C", "X"), ("C", "M"), ("X", "M"), ("M", "Y")]), ["X"], [{"C"}], [{"C"}]),
        (DAG(ebunch=[("C", "X"), ("C", "M"), ("X", "M"), ("M", "Y")], latents={"C"}), ["X"], [], []),
        (DAG(ebunch=[("Y", "X")]), ["X"], [], []),
        (DAG(ebunch=[("X", "M"), ("M", "Y")], roles={"adjustment": "M"}), ["X"], [set()], [set()]),
        (DAG(ebunch=[("Z", "X"), ("Z", "Y"), ("X", "Y"), ("Z", "W")]), ["X"], [{"Z"}], [{"Z"}, {"W", "Z"}]),
        (DAG(ebunch=[("Z", "X"), ("Z", "Y"), ("X", "Y"), ("X2", "Y")]), ["X", "X2"], [{"Z"}], [{"Z"}]),
        (
            DAG(ebunch=[("W", "Z1"), ("Z1", "X"), ("Z1", "Y"), ("Z2", "X2"), ("Z2", "Y"), ("X", "X2"), ("X2", "Y")]),
            ["X", "X2"],
            [{"Z1", "Z2"}],
            [{"Z1", "Z2"}, {"W", "Z1", "Z2"}],
        ),
        (
            DAG(ebunch=[("X", "M"), ("M", "X2"), ("U", "M"), ("U", "Y"), ("X2", "Y")], latents={"U"}),
            ["X", "X2"],
            [],
            [],
        ),
        # Games 1 to 6 from The Book of Why
        (DAG(ebunch=[("X", "A"), ("A", "Y"), ("A", "B")]), ["X"], [set()], [set()]),
        (
            DAG(ebunch=[("X", "E"), ("E", "Y"), ("A", "B"), ("A", "X"), ("B", "C"), ("D", "B"), ("D", "E")]),
            ["X"],
            [set()],
            [
                set(),
                {"A"},
                {"D"},
                {"A", "B"},
                {"A", "C"},
                {"A", "D"},
                {"B", "D"},
                {"C", "D"},
                {"A", "B", "C"},
                {"A", "B", "D"},
                {"A", "C", "D"},
                {"B", "C", "D"},
                {"A", "B", "C", "D"},
            ],
        ),
        (
            DAG(ebunch=[("X", "Y"), ("X", "A"), ("B", "A"), ("B", "Y"), ("B", "X")]),
            ["X"],
            [{"B"}],
            [{"B"}, {"A", "B"}],
        ),
        (
            DAG(ebunch=[("A", "X"), ("A", "B"), ("C", "B"), ("C", "Y"), ("X", "Y")]),
            ["X"],
            [set()],
            [set(), {"A"}, {"C"}, {"A", "B"}, {"A", "C"}, {"B", "C"}, {"A", "B", "C"}],
        ),
        (
            DAG(ebunch=[("A", "X"), ("A", "B"), ("C", "B"), ("C", "Y"), ("X", "Y"), ("B", "X")]),
            ["X"],
            [{"C"}, {"A", "B"}],
            [{"C"}, {"A", "B"}, {"A", "C"}, {"B", "C"}, {"A", "B", "C"}],
        ),
        (
            DAG(
                ebunch=[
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
                ]
            ),
            ["X"],
            [{"A", "D"}, {"B", "D"}, {"C", "D"}, {"D", "E"}],
            [
                {"A", "D"},
                {"B", "D"},
                {"C", "D"},
                {"D", "E"},
                {"A", "B", "D"},
                {"A", "C", "D"},
                {"A", "D", "E"},
                {"B", "C", "D"},
                {"B", "D", "E"},
                {"C", "D", "E"},
                {"A", "B", "C", "D"},
                {"A", "B", "D", "E"},
                {"A", "C", "D", "E"},
                {"B", "C", "D", "E"},
                {"A", "B", "C", "D", "E"},
            ],
        ),
        (
            PDAG(edge_list=[("A", "X", "->"), ("B", "X", "->"), ("X", "Y", "->"), ("A", "Y", "->")]),
            ["X"],
            [{"A"}],
            [{"A"}, {"A", "B"}],
        ),
        (PDAG(edge_list=[("X", "Z", "--"), ("Z", "Y", "--"), ("X", "Y", "--")]), ["X"], [], []),
        (ADMG(edge_list=[("Z", "X", "->"), ("X", "Y", "->"), ("Z", "Y", "<>")]), ["X"], [{"Z"}], [{"Z"}]),
        (ADMG(edge_list=[("X", "Y", "->"), ("X", "Y", "<>")]), ["X"], [], []),
        (ADMG(edge_list=[("X", "M", "->"), ("M", "Y", "->"), ("X", "Y", "<>")]), ["X"], [], []),
        (
            MAG(edge_list=[("C", "V", "->"), ("V", "X", "<>"), ("V", "Y", "->"), ("X", "Y", "->")]),
            ["X"],
            [{"V"}],
            [{"V"}, {"C", "V"}],
        ),
        (MAG(edge_list=[("Z", "X", "<>"), ("Z", "Y", "->"), ("X", "Y", "->")]), ["X"], [], []),
    ],
)
def test_identify(graph, exposures, minimal_sets, all_sets):
    graph = graph.with_role(role="exposures", variables=exposures).with_role(role="outcomes", variables="Y")

    if minimal_sets is not None:
        adjusted_graph, success = Adjustment(variant="minimal").identify(graph)
        assert success is bool(minimal_sets)
        assert set(adjusted_graph.get_role("adjustment")) in (minimal_sets or [set()])

    adjusted_graphs, success = Adjustment(variant="all").identify(graph)
    assert success is bool(all_sets)
    assert {frozenset(g.get_role("adjustment")) for g in adjusted_graphs} == {frozenset(s) for s in all_sets}
