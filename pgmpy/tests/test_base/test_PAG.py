import pytest

from pgmpy.base import PAG


def test_init_and_add_edge():
    pag = PAG(edge_list=[("A", "B", "o>"), ("B", "C", "oo")], exposures={"A"})

    assert (pag.get_marker(u="B", v="A"), pag.get_marker(u="A", v="B")) == ("o", ">")
    assert sorted(pag.get_edges(data=True)) == [("A", "B", "o>"), ("B", "C", "oo")]
    assert pag.exposures == {"A"}

    with pytest.raises(ValueError, match="already has an edge between B and A"):
        pag.add_edge(u="B", v="A", edge_type="<>")
    with pytest.raises(ValueError, match="Latent variables are not supported"):
        PAG(edge_list=[("A", "B", "oo")], latents={"A"})

    pag.set_marker(u="C", v="B", marker=">")
    assert pag.get_edge_type(u="B", v="C") == {"<o"}


# Expected PAGs from pcalg 2.7.11: udag2pag(amat, sepset, rules = c(rep(TRUE, 4), rep(FALSE, 3), rep(TRUE, 3)),
# orientCollider = FALSE).
@pytest.mark.parametrize(
    ("edges", "separating_sets", "expected"),
    [
        (
            [("A", "B", "o>"), ("B", "C", "oo")],
            {("A", "C"): ("B",)},
            [("A", "B", "o>"), ("B", "C", "->")],
        ),
        (
            [("A", "B", "->"), ("B", "C", "<>"), ("A", "C", "oo")],
            {},
            [("A", "B", "->"), ("A", "C", "o>"), ("B", "C", "<>")],
        ),
        (
            [("A", "B", "o>"), ("C", "B", "o>"), ("A", "D", "oo"), ("C", "D", "oo"), ("D", "B", "oo")],
            {("A", "C"): ("D",)},
            [("A", "B", "o>"), ("A", "D", "oo"), ("C", "B", "o>"), ("C", "D", "oo"), ("D", "B", "o>")],
        ),
        (
            [("D", "A", "o>"), ("B", "A", "o>"), ("A", "C", "->"), ("B", "C", "oo")],
            {("D", "C"): ("A", "B"), ("D", "B"): ()},
            [("A", "C", "->"), ("B", "A", "o>"), ("B", "C", "->"), ("D", "A", "o>")],
        ),
        (
            [("D", "A", "o>"), ("B", "A", "o>"), ("A", "C", "->"), ("B", "C", "oo")],
            {("D", "C"): ("A",), ("D", "B"): ()},
            [("A", "B", "<>"), ("A", "C", "->"), ("B", "C", "<>"), ("D", "A", "o>")],
        ),
        (
            [("A", "B", "->"), ("B", "C", "->"), ("A", "C", "o>")],
            {},
            [("A", "B", "->"), ("A", "C", "->"), ("B", "C", "->")],
        ),
        (
            [("A", "C", "o>"), ("A", "B", "oo"), ("B", "D", "oo"), ("D", "C", "o>")],
            {("A", "D"): ("B",), ("B", "C"): ("D",)},
            [("A", "B", "oo"), ("A", "C", "->"), ("B", "D", "oo"), ("D", "C", "->")],
        ),
        (
            [("A", "C", "o>"), ("B", "C", "->"), ("D", "C", "->"), ("A", "B", "oo"), ("A", "D", "oo")],
            {("B", "D"): ("A",)},
            [("A", "B", "oo"), ("A", "C", "->"), ("A", "D", "oo"), ("B", "C", "->"), ("D", "C", "->")],
        ),
        (
            [("A", "B", "--"), ("B", "C", "->"), ("A", "C", "o>")],
            {},
            [("A", "B", "--"), ("A", "C", "o>"), ("B", "C", "->")],
        ),
        (
            [("D1", "A", "o>"), ("D2", "A", "o>"), ("B", "A", "o>"), ("A", "C", "->"), ("B", "C", "oo")],
            {("D2", "C"): ("A", "B")},
            [("A", "C", "->"), ("B", "A", "o>"), ("B", "C", "->"), ("D1", "A", "o>"), ("D2", "A", "o>")],
        ),
        (
            [("A", "B", "->"), ("B", "C", "<>"), ("A", "C", "-o"), ("C", "D", "->"), ("D", "A", "->")],
            {},
            [("A", "B", "->"), ("B", "C", "<>"), ("C", "A", "o-"), ("C", "D", "->"), ("D", "A", "->")],
        ),
        (
            [
                ("A", "B", "<>"),
                ("C", "B", "<>"),
                ("A", "D", "oo"),
                ("C", "D", "oo"),
                ("D", "B", "-o"),
                ("B", "X", "->"),
                ("X", "D", "->"),
                ("X", "A", "->"),
                ("X", "C", "->"),
            ],
            {},
            [
                ("A", "B", "<>"),
                ("A", "D", "oo"),
                ("B", "C", "<>"),
                ("B", "D", "o-"),
                ("B", "X", "->"),
                ("C", "D", "oo"),
                ("X", "A", "->"),
                ("X", "C", "->"),
                ("X", "D", "->"),
            ],
        ),
        (
            [
                ("D", "A", "o>"),
                ("B", "A", "o>"),
                ("A", "C", "->"),
                ("B", "C", "o-"),
                ("B", "X", "->"),
                ("X", "C", "->"),
            ],
            {("D", "C"): ("A",)},
            [
                ("A", "B", "<>"),
                ("A", "C", "->"),
                ("B", "C", "<>"),
                ("B", "X", "->"),
                ("D", "A", "o>"),
                ("X", "C", "->"),
            ],
        ),
        (
            [
                ("A", "B", "-o"),
                ("B", "C", "->"),
                ("C", "D", "->"),
                ("D", "E", "->"),
                ("E", "A", "->"),
                ("A", "C", "o>"),
            ],
            {},
            [
                ("A", "C", "o>"),
                ("B", "A", "o-"),
                ("B", "C", "->"),
                ("C", "D", "->"),
                ("D", "E", "->"),
                ("E", "A", "->"),
            ],
        ),
    ],
    ids=[
        "R1",
        "R2",
        "R3",
        "R4_in_sepset",
        "R4_not_in_sepset",
        "R8",
        "R9",
        "R10",
        "R8_undirected_unchanged",
        "R4_skips_missing_sepset",
        "R2_cycle_skipped",
        "R3_cycle_skipped",
        "R4_bidirected_no_transient_cycle",
        "R8_cycle_skipped",
    ],
)
def test_apply_orientation_rules(edges, separating_sets, expected):
    pag = PAG(edge_list=edges)
    separating_sets = {frozenset(pair): sepset for pair, sepset in separating_sets.items()}

    oriented = pag.apply_orientation_rules(separating_sets=separating_sets)

    assert sorted(oriented.get_edges(data=True)) == expected
    assert sorted(pag.get_edges(data=True)) == sorted(PAG(edge_list=edges).get_edges(data=True))
    assert pag.apply_orientation_rules(separating_sets=separating_sets, inplace=True) is None
    assert pag == oriented
