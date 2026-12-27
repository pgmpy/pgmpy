import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from pgmpy.base import DAG, PDAG
from pgmpy.causal_discovery import SP
from pgmpy.example_models import load_model


def expected_failed_checks(estimator):
    return {
        "check_fit_score_takes_y": "Causal discovery estimators do not take y parameter in score method.",
        "check_n_features_in_after_fitting": "Failing for score method (not for fit) for unknown reason.",
    }


@parametrize_with_checks(
    [SP(max_iter=2)],
    expected_failed_checks=expected_failed_checks,
)
def test_sp_compatibility(estimator, check):
    check(estimator)


@pytest.fixture
def cancer_data():
    model = load_model("bnlearn/cancer")
    return model.simulate(n_samples=1000, rng=42)


class TestSP:
    def test_chain_recovery_and_attributes(self, cancer_data):
        est = SP(ci_test="g_sq", return_type="dag", rng=42)
        est.fit(cancer_data)
        assert isinstance(est.causal_graph_, DAG)

        assert set(est.causal_graph_.edges()) == {("Xray", "Cancer"), ("Smoker", "Cancer")}
        assert est.n_features_in_ == cancer_data.shape[1]
        assert list(est.feature_names_in_) == list(cancer_data.columns)

        adj = est.adjacency_matrix_
        assert sorted(adj.index) == sorted(cancer_data.columns)
        assert sorted(adj.columns) == sorted(cancer_data.columns)
        assert np.all(np.diag(adj) == 0)

    def test_returns_pdag(self, cancer_data):
        est = SP(ci_test="g_sq", return_type="pdag")
        est.fit(cancer_data)
        assert isinstance(est.causal_graph_, PDAG)

    def test_seed_and_max_iter(self, cancer_data):
        est1 = SP(ci_test="g_sq", max_iter=10, rng=42)
        est2 = SP(ci_test="g_sq", max_iter=10, rng=42)
        est1.fit(cancer_data)
        est2.fit(cancer_data)
        assert set(est1.causal_graph_.edges()) == set(est2.causal_graph_.edges())
        assert est1.optimal_permutations_ == est2.optimal_permutations_


def dependent_chain_data(seed, n_samples=2000):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n_samples)
    b = np.where(rng.random(n_samples) < 0.9, a, 1 - a)
    c = np.where(rng.random(n_samples) < 0.9, b, 1 - b)
    d = rng.integers(0, 2, n_samples)
    e = np.where(rng.random(n_samples) < 0.9, d, 1 - d)
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d, "E": e})


class TestGSP:
    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
    def test_matches_exhaustive_edge_count(self, seed):
        df = dependent_chain_data(seed)

        exhaustive = SP(ci_test="g_sq", rng=seed, show_progress=False).fit(df)
        greedy = SP(ci_test="g_sq", variant="greedy", rng=seed, show_progress=False).fit(df)

        assert len(greedy.causal_graph_.edges()) == len(exhaustive.causal_graph_.edges())
        assert {frozenset(edge) for edge in greedy.causal_graph_.edges()} == {
            frozenset(("A", "B")),
            frozenset(("B", "C")),
            frozenset(("D", "E")),
        }
        assert greedy.optimal_permutations_

    def test_pdag_and_reproducibility(self, cancer_data):
        first = SP(ci_test="g_sq", variant="greedy", return_type="pdag", rng=42, show_progress=False).fit(cancer_data)
        second = SP(ci_test="g_sq", variant="greedy", return_type="pdag", rng=42, show_progress=False).fit(cancer_data)

        assert isinstance(first.causal_graph_, PDAG)
        assert set(first.causal_graph_.edges()) == set(second.causal_graph_.edges())
        assert first.optimal_permutations_ == second.optimal_permutations_

    def test_reversal_retests_independence(self):
        df = dependent_chain_data(0)[["A", "B", "C"]]
        estimator = SP(ci_test="g_sq", rng=0, show_progress=False)
        estimator.fit(df)

        edges = estimator._build_imap_edges(("A", "C", "B"))
        assert len(edges) == 3

        graph = DAG()
        graph.add_nodes_from(df.columns)
        graph.add_edges_from(edges)
        reversed_graph = estimator._reverse_if_covered(graph, "C", "B")
        assert reversed_graph is not None

        new_edges = estimator._build_imap_edges(tuple(nx.topological_sort(reversed_graph)))
        assert {frozenset(edge) for edge in new_edges} == {frozenset(("A", "B")), frozenset(("B", "C"))}

    def test_reverse_if_covered(self):
        graph = DAG([("A", "B"), ("A", "C"), ("B", "C")])
        estimator = SP()

        assert estimator._reverse_if_covered(graph, "A", "C") is None

        reversed_graph = estimator._reverse_if_covered(graph, "B", "C")
        assert set(reversed_graph.edges()) == {("A", "B"), ("A", "C"), ("C", "B")}
        assert set(graph.edges()) == {("A", "B"), ("A", "C"), ("B", "C")}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"variant": "exact"},
            {"variant": "greedy", "search_depth": 0},
            {"variant": "greedy", "n_runs": 0},
            {"variant": "greedy", "max_iter": 10},
        ],
    )
    def test_validation(self, kwargs, cancer_data):
        with pytest.raises(ValueError):
            SP(ci_test="g_sq", show_progress=False, **kwargs).fit(cancer_data)
