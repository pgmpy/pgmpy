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


def test_orient_colliders():
    pag = PAG(edge_list=[("A", "B", "oo"), ("B", "C", "oo"), ("C", "D", "oo")])

    oriented = pag.orient_colliders(colliders=[("A", "C", "B"), ("B", "D", "C")])

    assert sorted(oriented.get_edges(data=True)) == [("A", "B", "o>"), ("B", "C", "<>"), ("D", "C", "o>")]
    assert sorted(pag.get_edges(data=True)) == [("A", "B", "oo"), ("B", "C", "oo"), ("C", "D", "oo")]
    assert pag.orient_colliders(colliders=[("A", "C", "B"), ("B", "D", "C")], inplace=True) is None
    assert pag == oriented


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
    ],
    ids=["R1", "R2", "R3", "R4_in_sepset", "R4_not_in_sepset", "R8", "R9", "R10"],
)
def test_apply_orientation_rules(edges, separating_sets, expected):
    pag = PAG(edge_list=edges)
    separating_sets = {frozenset(pair): sepset for pair, sepset in separating_sets.items()}

    oriented = pag.apply_orientation_rules(separating_sets=separating_sets)

    assert sorted(oriented.get_edges(data=True)) == expected
    assert sorted(pag.get_edges(data=True)) == sorted(PAG(edge_list=edges).get_edges(data=True))
    assert pag.apply_orientation_rules(separating_sets=separating_sets, inplace=True) is None
    assert pag == oriented
