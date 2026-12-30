import numpy as np
import pandas as pd
import pytest

from pgmpy.base import PAG, PDAG
from pgmpy.causal_discovery import ExpertKnowledge


class TestExpertKnowledge:
    def test_repr_and_str_empty(self):
        ek = ExpertKnowledge()
        assert repr(ek) == (
            "Expert Knowledge: 0 required edges, 0 forbidden edges, temporal order on 0 nodes, and 0 search space edges"
        )
        assert str(ek) == "Expert Knowledge:"

    def test_repr_and_str_populated(self):
        ek = ExpertKnowledge(
            required_edges=[("A", "B")],
            temporal_order=[["A"], ["B"]],
            forbidden_edges=[("C", "D")],
            search_space=[("A", "B"), ("B", "C")],
        )
        assert repr(ek) == (
            "Expert Knowledge: 1 required edges, 1 forbidden edges, temporal order on 2 nodes, and 2 search space edges"
        )
        assert "Expert Knowledge:\n" in str(ek)
        assert "Required Edges: {('A', 'B')}" in str(ek)
        assert "Forbidden Edges: {('C', 'D')}" in str(ek)
        assert "Search Space: {" in str(ek)  # Sets are unordered, so check prefix and then individual elements.

        # Check individual elements to avoid flakiness with set representation
        assert "('A', 'B')" in str(ek)
        assert "('B', 'C')" in str(ek)
        assert "Temporal Order: [['A'], ['B']]" in str(ek)

        # A strategy-string search space is described, not counted character-by-character.
        ek_screen = ExpertKnowledge(search_space="marginally_dependent")
        assert "marginally_dependent" in repr(ek_screen)
        assert "search space edges" not in repr(ek_screen)
        assert "marginally_dependent" in str(ek_screen)

    def test_fit_temporal_required_forbidden(self):
        data = pd.DataFrame({c: [0, 1] for c in ["A", "B", "C", "D"]})
        ek = ExpertKnowledge(
            forbidden_edges=[("A", "B")],
            required_edges=[("C", "D")],
            temporal_order=[["A"], ["B", "C"], ["D"]],
        )
        ek.fit(data)

        assert ek.temporal_ordering_ == {"A": 0, "B": 1, "C": 1, "D": 2}
        assert ek.required_edges_ == {("C", "D")}
        # forbidden_edges_ = user forbidden + temporal complement (later tier -> earlier tier)
        assert ek.forbidden_edges_ == {
            ("A", "B"),  # user-specified
            ("B", "A"),
            ("C", "A"),  # tier 1 -> tier 0
            ("D", "A"),
            ("D", "B"),
            ("D", "C"),  # tier 2 -> lower tiers
        }
        # Pristine constructor attributes are stored verbatim and untouched; fit is idempotent.
        assert ek.forbidden_edges == [("A", "B")]
        forbidden_first = set(ek.forbidden_edges_)
        ek.fit(data)
        assert ek.forbidden_edges_ == forbidden_first

    def test_fit_search_space_complement(self):
        data = pd.DataFrame({c: [0, 1] for c in ["A", "B", "C"]})
        ek = ExpertKnowledge(search_space=[("A", "B"), ("B", "C")])
        ek.fit(data)

        assert ek.search_space_ == {("A", "B"), ("B", "C")}
        # forbidden_edges_ = all directed pairs not in the search space
        assert ek.forbidden_edges_ == {("A", "C"), ("B", "A"), ("C", "A"), ("C", "B")}
        # pristine search_space stored verbatim and untouched
        assert ek.search_space == [("A", "B"), ("B", "C")]

    def test_screening_search_space(self):
        # Y is a noisy copy of X (strongly dependent); Z is independent noise.
        rng = np.random.default_rng(42)
        n = 2000
        x = rng.integers(0, 2, size=n)
        y = x.copy()
        flip = rng.random(n) < 0.1
        y[flip] = 1 - y[flip]
        data = pd.DataFrame({"X": x, "Y": y, "Z": rng.integers(0, 2, size=n)})

        # ci_test defaults to None -> auto-detected from the (discrete) data.
        ek = ExpertKnowledge(search_space="marginally_dependent")
        screened = ek._screening_search_space(data)

        # The dependent pair X-Y is screened in (both directions); the independent Z is excluded.
        assert screened == {("X", "Y"), ("Y", "X")}
        # The strategy string is stored verbatim; the helper does not mutate the instance.
        assert ek.search_space == "marginally_dependent"

        # fit resolves the strategy into search_space_; forbidden_edges_ is its complement.
        ek.fit(data)
        assert ek.search_space_ == {("X", "Y"), ("Y", "X")}
        assert ek.forbidden_edges_ == {("X", "Z"), ("Y", "Z"), ("Z", "X"), ("Z", "Y")}

    def test_apply_to_orients_required_forbidden_and_warns(self):
        data = pd.DataFrame({c: [0, 1] for c in ["A", "B", "C", "D", "E", "F"]})
        ek = ExpertKnowledge(
            required_edges=[("A", "B"), ("E", "F")],
            forbidden_edges=[("C", "D")],
        )
        pdag = PDAG(
            edge_list=[("F", "E", "->"), ("A", "B", "--"), ("C", "D", "--")],
        )

        edges = pdag.get_edges()
        with pytest.warns(UserWarning, match="fit.*apply_to"):
            assert ek.apply_to(pdag) is pdag
        assert pdag.get_edges() == edges

        ek.fit(data)
        with pytest.warns(UserWarning, match="Required edge E->F is absent or oppositely oriented"):
            ek.apply_to(pdag)

        # required A-B oriented A->B; forbidden C->D oriented away (D->C)
        assert ("A", "B") in pdag.directed_edges
        assert ("D", "C") in pdag.directed_edges
        # required E->F conflicts with existing F->E: warned and left as-is
        assert ("F", "E") in pdag.directed_edges

        pag = PAG(edge_list=[("F", "E", "o>"), ("A", "B", "oo"), ("C", "D", "oo")])

        with pytest.warns(UserWarning, match="Required edge E->F is absent or oppositely oriented"):
            ek.apply_to(pag)

        assert sorted(pag.get_edges(data=True)) == [("A", "B", "->"), ("D", "C", "o>"), ("F", "E", "o>")]

        # Cycle-creating required/forbidden constraints warn and leave the edge completely unchanged.
        pag_req_cycle = PAG(edge_list=[("A", "B", "oo"), ("B", "C", "->"), ("C", "A", "->")])
        with pytest.warns(UserWarning, match="directed cycle"):
            ExpertKnowledge(required_edges=[("A", "B")]).fit().apply_to(pag_req_cycle)
        assert sorted(pag_req_cycle.get_edges(data=True)) == [("A", "B", "oo"), ("B", "C", "->"), ("C", "A", "->")]

        pag_forb_cycle = PAG(edge_list=[("A", "B", "o-"), ("A", "C", "->"), ("C", "B", "->")])
        with pytest.warns(UserWarning, match="directed cycle"):
            ExpertKnowledge(forbidden_edges=[("A", "B")]).fit().apply_to(pag_forb_cycle)
        assert sorted(pag_forb_cycle.get_edges(data=True)) == [("A", "B", "o-"), ("A", "C", "->"), ("C", "B", "->")]

        pdag_forb_cycle = PDAG(edge_list=[("A", "B", "--"), ("A", "C", "->"), ("C", "B", "->")])
        with pytest.warns(UserWarning, match="directed cycle"):
            ExpertKnowledge(forbidden_edges=[("A", "B")]).fit().apply_to(pdag_forb_cycle)
        assert sorted(pdag_forb_cycle.get_edges(data=True)) == [("A", "B", "--"), ("A", "C", "->"), ("C", "B", "->")]

        pdag_req_cycle = PDAG(edge_list=[("A", "B", "--"), ("B", "C", "->"), ("C", "A", "->")])
        with pytest.warns(UserWarning, match="directed cycle"):
            ExpertKnowledge(required_edges=[("A", "B")]).fit().apply_to(pdag_req_cycle)
        assert sorted(pdag_req_cycle.get_edges(data=True)) == [("A", "B", "--"), ("B", "C", "->"), ("C", "A", "->")]

    def test_fit_without_data_resolves_declarative_knowledge(self):
        # forbidden/required/temporal knowledge needs no data, so fit() works without it.
        ek = ExpertKnowledge(
            forbidden_edges=[("A", "B")],
            required_edges=[("C", "D")],
            temporal_order=[["A"], ["B", "C"], ["D"]],
        )
        ek.fit()  # no data

        assert ek.temporal_ordering_ == {"A": 0, "B": 1, "C": 1, "D": 2}
        assert ek.required_edges_ == {("C", "D")}
        assert ek.forbidden_edges_ == {("A", "B"), ("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")}
        assert ek.search_space_ == set()

    def test_fit_without_data_raises_when_data_required(self):
        # Both a screening strategy and an explicit whitelist need the dataset.
        with pytest.raises(ValueError, match="data"):
            ExpertKnowledge(search_space="marginally_dependent").fit()
        with pytest.raises(ValueError, match="data"):
            ExpertKnowledge(search_space=[("A", "B")]).fit()

    def test_unknown_search_space_strategy_raises(self):
        data = pd.DataFrame({c: [0, 1] for c in ["A", "B"]})
        with pytest.raises(ValueError, match="marginally_dependent"):
            ExpertKnowledge(search_space="bogus").fit(data)

    def test_fit_variable_presence_validation(self):
        data = pd.DataFrame({c: [0, 1] for c in ["A", "B"]})

        with pytest.raises(ValueError, match="search_space"):
            ExpertKnowledge(search_space=[("A", "Z")]).fit(data)

        with pytest.raises(ValueError, match="root_nodes"):
            ExpertKnowledge(root_nodes=["Z"]).fit(data)

        # "marginally_dependent" is a strategy string, not a set of variable names, so it must
        # not be checked against `data.columns`.
        ek = ExpertKnowledge(search_space="marginally_dependent")
        ek.fit(data)
        assert ek.search_space_ == set()

    def test_root_nodes_generate_forbidden_edges(self):
        data = pd.DataFrame(
            {
                "Age": [0, 1],
                "Income": [0, 1],
                "Education": [0, 1],
            }
        )

        ek = ExpertKnowledge(root_nodes=["Age", "Income"])
        ek.fit(data)

        # Incoming edges to root nodes should be forbidden
        assert ("Education", "Age") in ek.forbidden_edges_
        assert ("Education", "Income") in ek.forbidden_edges_

        # Outgoing edges from root nodes should remain allowed
        assert ("Age", "Education") not in ek.forbidden_edges_
        assert ("Income", "Education") not in ek.forbidden_edges_
