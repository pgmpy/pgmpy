import numpy as np
import pytest

from pgmpy.base import TimeseriesDAG


class TestTimeseriesDAG:
    def test_init(self):
        # test that a `TimeseriesDAG` accepts only the directed edge types it declares.
        assert sorted(TimeseriesDAG.SUPPORTED_EDGE_TYPES) == ["->", "<-"]

        with pytest.raises(ValueError, match="edge_type must be one of"):
            TimeseriesDAG(edge_list=[(("A", 0), ("B", 0), "--")])

    @pytest.mark.parametrize(
        "edge_list",
        [
            [(("A", 0), ("B", 0), "->"), (("B", 0), ("A", 0), "->")],
            [(("A", 0), ("B", 0), "->"), (("B", 0), ("C", 0), "->"), (("C", 0), ("A", 0), "->")],
        ],
        ids=["two_nodes", "three_nodes"],
    )
    def test_add_edge_rejects_contemporaneous_cycles(self, edge_list):
        # test that a cycle inside the present slice is rejected, as in any other `DAG`.
        with pytest.raises(ValueError, match="directed cycle"):
            TimeseriesDAG(edge_list=edge_list)

    def test_add_edge_allows_lagged_feedback(self):
        # test that `A -> B` and `B -> A` at lag 1 is a legal stationary structure, not a cycle.
        graph = TimeseriesDAG(edge_list=[(("A", -1), ("B", 0), "->"), (("B", -1), ("A", 0), "->")])

        assert sorted(graph.get_edges(lag_relative=True)) == [("A", "B", 1, "->"), ("B", "A", 1, "->")]
        assert graph.tau_max == 1

    def test_add_edge_rejects_a_cycle_through_time(self):
        # test that X(t) -> Y(t-1), Y -> Z, Z(t-1) -> X(t) is refused at its backwards-in-time link.
        graph = TimeseriesDAG(edge_list=[(("Y", 0), ("Z", 0), "->"), (("Z", -1), ("X", 0), "->")])

        with pytest.raises(ValueError, match="points backwards in time"):
            graph.add_edge(("X", 0), ("Y", -1), "->")
        assert len(graph.get_edges()) == 2

    def test_any_type_lookup_does_not_borrow_an_edge_type(self):
        # test that "any edge type" is `None` and not `"--"`, which a `TimeseriesDAG` does not declare.
        graph = TimeseriesDAG(edge_list=[(("A", -1), ("B", 0), "->")])

        assert "--" not in TimeseriesDAG.SUPPORTED_EDGE_TYPES
        assert graph.has_edge(("B", 0), ("A", -1))  # reversed: takes the endpoint-swap path
        assert graph.get_lag(("B", 0), ("A", -1)) == 1
        assert graph._normalize_edge(("B", 0), ("A", -1), None)[2] is None

    @pytest.mark.parametrize(
        ("mark", "lag"),
        [
            ("o-o", 0),  # unoriented: not in TimeseriesDAG.SUPPORTED_EDGE_TYPES
            ("x-x", 0),  # conflicting: no pgmpy edge type expresses it
            ("<->", 1),  # bidirected: a latent-confounder mark
        ],
    )
    def test_from_adjacency_rejects_marks_it_cannot_hold(self, mark, lag):
        # test that a mark whose edge type is not declared is refused, by name.
        array = np.full((2, 2, lag + 1), "", dtype="<U3")
        array[0, 1, lag] = mark
        if lag == 0:
            array[1, 0, 0] = mark

        with pytest.raises(ValueError, match="TimeseriesDAG can hold"):
            TimeseriesDAG.from_adjacency(array, variables=["A", "B"])

    @pytest.mark.parametrize("marked", ["o-o", 1], ids=["string_mark", "numeric"])
    def test_from_adjacency_rejects_unoriented_contemporaneous_link(self, marked):
        # test that a symmetric contemporaneous link is refused in both array layouts.
        if marked == 1:
            array = np.zeros((2, 2, 1), dtype=int)
            expected_error = "unoriented"
        else:
            array = np.full((2, 2, 1), "", dtype="<U3")
            expected_error = "TimeseriesDAG can hold"
        array[0, 1, 0] = array[1, 0, 0] = marked

        with pytest.raises(ValueError, match=expected_error):
            TimeseriesDAG.from_adjacency(array, variables=["A", "B"])

    def test_adjacency_round_trip(self):
        # test that a `TimeseriesDAG` survives a round trip through its tigramite array.
        graph = TimeseriesDAG(
            edge_list=[
                (("A", -1), ("A", 0), "->"),
                (("A", -2), ("B", 0), "->"),
                (("A", 0), ("B", 0), "->"),
            ]
        )
        array = graph.to_adjacency(encoding="tigramite")

        assert TimeseriesDAG.from_adjacency(array, encoding="tigramite", variables=graph.variables) == graph
