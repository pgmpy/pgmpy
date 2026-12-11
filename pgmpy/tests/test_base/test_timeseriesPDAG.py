import numpy as np
import pytest

from pgmpy.base import TimeseriesPDAG


class TestTimeseriesPDAG:
    def test_init(self):
        # test that a `TimeseriesPDAG` declares the unoriented edge type as well as the directed ones.
        assert sorted(TimeseriesPDAG.SUPPORTED_EDGE_TYPES) == ["--", "->", "<-"]

        with pytest.raises(ValueError, match="edge_type must be one of"):
            TimeseriesPDAG(edge_list=[(("A", 0), ("B", 0), "<>")])

    def test_add_edge_keeps_the_marks_of_a_backwards_undirected_link(self):
        # test that an unoriented link keeps its marks on the endpoints it was given.
        graph = TimeseriesPDAG(edge_list=[(("B", 0), ("A", 0), "--")])

        assert graph.get_edges(lag_relative=True) in ([("B", "A", 0, "--")], [("A", "B", 0, "--")])

    def test_add_edge_rejects_a_lagged_undirected_link(self):
        # test that only a contemporaneous link can be undirected, since time orients a lagged one.
        with pytest.raises(ValueError, match="lagged link is oriented by time"):
            TimeseriesPDAG(edge_list=[(("A", -1), ("B", 0), "--")])

        # the same link read from a tigramite array
        array = np.full((2, 2, 2), "", dtype="<U3")
        array[0, 1, 1] = "o-o"
        with pytest.raises(ValueError, match="lagged link is oriented by time"):
            TimeseriesPDAG.from_adjacency(array, variables=["A", "B"])

    @pytest.mark.parametrize("marked", ["o-o", 1], ids=["string_mark", "numeric"])
    def test_from_adjacency_holds_an_unoriented_contemporaneous_link(self, marked):
        # test that a symmetric contemporaneous link becomes "--", in both array layouts.
        if marked == 1:
            array = np.zeros((2, 2, 1), dtype=int)
        else:
            array = np.full((2, 2, 1), "", dtype="<U3")
        array[0, 1, 0] = array[1, 0, 0] = marked

        graph = TimeseriesPDAG.from_adjacency(array, variables=["A", "B"])

        assert graph.get_edges(lag_relative=True) == [("A", "B", 0, "--")]

    def test_from_adjacency_rejects_a_conflicting_mark(self):
        # test that `x-x` is refused even here, no pgmpy edge type expressing it.
        array = np.full((2, 2, 1), "", dtype="<U3")
        array[0, 1, 0] = array[1, 0, 0] = "x-x"

        with pytest.raises(ValueError, match="TimeseriesPDAG can hold"):
            TimeseriesPDAG.from_adjacency(array, variables=["A", "B"])

    def test_to_adjacency_refusal_names_the_class(self):
        # test that the message says which class refused, since the base class is private.
        with pytest.raises(ValueError, match="TimeseriesPDAG only supports"):
            TimeseriesPDAG(edge_list=[(("A", 0), ("B", 0), "--")]).to_adjacency(encoding="pcalg")

    def test_adjacency_round_trip(self):
        # test that an unoriented contemporaneous link survives a round trip through the array.
        graph = TimeseriesPDAG(edge_list=[(("A", 0), ("B", 0), "--"), (("A", -1), ("B", 0), "->")])
        array = graph.to_adjacency(encoding="tigramite")

        assert TimeseriesPDAG.from_adjacency(array, encoding="tigramite", variables=graph.variables) == graph
