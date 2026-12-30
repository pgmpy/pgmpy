#!/usr/bin/env python3


import networkx as nx
import numpy as np
import pandas as pd
import pytest
from pyparsing import ParseException
from skbase.utils.dependencies import _check_soft_dependencies

import pgmpy.tests.help_functions as hf
from pgmpy.base import ADMG, DAG
from pgmpy.causal_discovery import ExpertKnowledge
from pgmpy.ci_tests import Pearsonr
from pgmpy.example_models import load_model
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.readwrite import DagittyReader, DagittyWriter, LavaanReader, LavaanWriter


class TestDAGCreation:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.graph = DAG()

    def test_class_init_without_data(self):
        assert isinstance(self.graph, DAG)

    def test_class_init_with_data_string(self):
        self.graph = DAG([("a", "b"), ("b", "c")])
        assert sorted(self.graph.nodes()) == ["a", "b", "c"]
        assert hf.recursive_sorted(self.graph.edges()) == [["a", "b"], ["b", "c"]]
        assert self.graph.latents == set()

        self.graph = DAG([("a", "b"), ("b", "c")], latents=["b"])
        assert sorted(self.graph.nodes()) == ["a", "b", "c"]
        assert hf.recursive_sorted(self.graph.edges()) == [["a", "b"], ["b", "c"]]
        assert self.graph.latents == {"b"}

        assert sorted(DAG(ebunch=[], exposures={"x"}, roles={"outcomes": "y"}).nodes()) == ["x", "y"]

    def test_class_init_with_adj_matrix_dict_of_dict(self):
        adj = {"a": {"b": 4, "c": 3}, "b": {"c": 2}}
        self.graph = DAG(adj, latents={"a"})
        assert self.graph.latents == set("a")
        assert sorted(self.graph.nodes()) == ["a", "b", "c"]
        assert self.graph.adj["a"]["c"]["weight"] == 3

    def test_class_init_with_adj_matrix_dict_of_list(self):
        adj = {"a": ["b", "c"], "b": ["c"]}
        self.graph = DAG(adj, latents={"a"})
        assert self.graph.latents == set("a")
        assert sorted(self.graph.nodes()) == ["a", "b", "c"]

    def test_class_init_with_pd_adj_df(self):
        df = pd.DataFrame([[0, 3], [0, 0]])
        self.graph = DAG(df, latents={0})
        assert self.graph.latents == {0}
        assert sorted(self.graph.nodes()) == [0, 1]
        assert self.graph.adj[0][1]["weight"] == {"weight": 3}  # None

    def test_variable_name_contains_non_string_adj_matrix(self):
        df = pd.DataFrame([[0, 3], [0, 0]])
        self.graph = DAG(df)
        assert self.graph._variable_name_contains_non_string() == (0, int)

    def test_variable_name_contains_non_string_mixed_types(self):
        self.graph = DAG([("a", "b"), ("b", "c"), ("a", 3.2)])
        self.graph.nodes()
        assert self.graph._variable_name_contains_non_string() == (3.2, float)

    def test_add_node_string(self):
        self.graph = DAG()
        self.graph.add_node("a")
        assert list(self.graph.nodes()) == ["a"]
        assert self.graph.latents == set()

    def test_add_node_nonstring(self):
        self.graph = DAG()
        self.graph.add_node(1)
        assert sorted(self.graph.nodes()) == [1]
        assert self.graph.latents == set()

    def test_add_nodes_from_string(self):
        self.graph = DAG()
        self.graph.add_nodes_from(["a", "b", "c", "d"])
        assert sorted(self.graph.nodes()) == ["a", "b", "c", "d"]
        assert self.graph.latents == set()

    def test_add_nodes_from_non_string(self):
        self.graph = DAG()
        self.graph.add_nodes_from([1, 2, 3, 4])
        assert sorted(self.graph.nodes()) == [1, 2, 3, 4]
        assert self.graph.latents == set()

    def test_add_node_weight(self):
        self.graph = DAG()
        self.graph.add_node("weighted_a", weight=0.3)
        assert self.graph.nodes["weighted_a"]["weight"] == 0.3
        assert self.graph.latents == set()

    def test_add_edge_string(self):
        self.graph.add_edge("d", "e")
        assert sorted(self.graph.nodes()) == ["d", "e"]
        assert list(self.graph.edges()) == [("d", "e")]
        self.graph.add_nodes_from(["a", "b", "c"])
        self.graph.add_edge("a", "b")
        assert hf.recursive_sorted(self.graph.edges()) == [["a", "b"], ["d", "e"]]

    def test_add_edge_nonstring(self):
        self.graph.add_edge(1, 2)
        assert sorted(self.graph.nodes()) == [1, 2]
        assert hf.recursive_sorted(self.graph.edges()) == [[1, 2]]

    def test_add_edges_from_string(self):
        self.graph.add_edges_from([("a", "b"), ("b", "c")])
        assert sorted(self.graph.nodes()) == ["a", "b", "c"]
        assert hf.recursive_sorted(self.graph.edges()) == [["a", "b"], ["b", "c"]]
        self.graph.add_nodes_from(["d", "e", "f"])
        self.graph.add_edges_from([("d", "e"), ("e", "f")])
        assert sorted(self.graph.nodes()) == ["a", "b", "c", "d", "e", "f"]
        assert hf.recursive_sorted(self.graph.edges()) == hf.recursive_sorted(
            [("a", "b"), ("b", "c"), ("d", "e"), ("e", "f")]
        )

    def test_add_edges_from_nonstring(self):
        self.graph.add_edges_from([(1, 2), (2, 3)])
        assert sorted(self.graph.nodes()) == [1, 2, 3]
        assert hf.recursive_sorted(self.graph.edges()) == [[1, 2], [2, 3]]

    def test_add_edge_weight(self):
        self.graph.add_edge("a", "b", weight=0.3)
        assert self.graph.adj["a"]["b"]["weight"] == 0.3

    def test_add_edges_from_weight(self):
        self.graph.add_edges_from([("b", "c"), ("c", "d")], weights=[0.5, 0.6])
        assert self.graph.adj["b"]["c"]["weight"] == 0.5
        assert self.graph.adj["c"]["d"]["weight"] == 0.6

        self.graph.add_edges_from([("e", "f")])
        assert self.graph.adj["e"]["f"]["weight"] is None

    def test_update_node_parents_bm_constructor(self):
        self.graph = DAG([("a", "b"), ("b", "c")])
        assert list(self.graph.predecessors("a")) == []
        assert list(self.graph.predecessors("b")) == ["a"]
        assert list(self.graph.predecessors("c")) == ["b"]

    def test_update_node_parents(self):
        self.graph.add_nodes_from(["a", "b", "c"])
        self.graph.add_edges_from([("a", "b"), ("b", "c")])
        assert list(self.graph.predecessors("a")) == []
        assert list(self.graph.predecessors("b")) == ["a"]
        assert list(self.graph.predecessors("c")) == ["b"]

    def test_get_leaves(self):
        self.graph.add_edges_from([("A", "B"), ("B", "C"), ("B", "D"), ("D", "E"), ("D", "F"), ("A", "G")])
        assert sorted(self.graph.get_leaves()) == sorted(["C", "G", "E", "F"])

    def test_get_roots(self):
        self.graph.add_edges_from([("A", "B"), ("B", "C"), ("B", "D"), ("D", "E"), ("D", "F"), ("A", "G")])
        assert ["A"] == self.graph.get_roots()
        self.graph.add_edge("H", "G")
        assert sorted(["A", "H"]) == sorted(self.graph.get_roots())

    def test_init_with_cycle(self):
        with pytest.raises(ValueError):
            DAG([("a", "a")])
        with pytest.raises(ValueError):
            DAG([("a", "b"), ("b", "a")])
        with pytest.raises(ValueError):
            DAG([("a", "b"), ("b", "c"), ("c", "a")])

    def test_get_ancestral_graph(self):
        dag = DAG([("A", "C"), ("B", "C"), ("D", "A"), ("D", "B")])
        anc_dag = dag.get_ancestral_graph(["A", "B"])
        assert set(anc_dag.edges()) == {("D", "A"), ("D", "B")}
        with pytest.raises(ValueError):
            dag.get_ancestral_graph(["A", "gibber"])

    def test_to_pdag(self):
        dag = DAG([("X", "Z"), ("Z", "W"), ("Y", "U")])
        pdag = dag.to_pdag()

        # Expected edges in the PDAG
        expected_edges = {
            ("Y", "U", "--"),
            ("Z", "W", "--"),
            ("X", "Z", "--"),
        }

        # Check that all expected edges are present
        assert set(pdag.get_edges(data=True)) == expected_edges

        # Check that the PDAG has the correct number of nodes
        assert set(pdag.nodes()) == {"X", "Y", "Z", "W", "U"}

        # Check that there are no latent variables
        assert pdag.latents == set()

        # Expert knowledge orients X -> Z, and Meek's rules then orient Z -> W
        knowledge = ExpertKnowledge(required_edges=[("X", "Z")])
        pdag = dag.to_pdag(expert_knowledge=knowledge)
        assert not hasattr(knowledge, "forbidden_edges_")
        assert set(pdag.get_edges(data=True)) == {("X", "Z", "->"), ("Z", "W", "->"), ("Y", "U", "--")}

        # W -> Z alone is possible, but together with X -> Z it would introduce a new collider.
        reverse = ExpertKnowledge(required_edges=[("W", "Z")]).fit()
        assert dag.to_pdag(reverse).directed_edges == {("W", "Z"), ("Z", "X")}
        conflicting = ExpertKnowledge(required_edges=[("X", "Z"), ("W", "Z"), ("Y", "U")]).fit()
        with pytest.warns(UserWarning, match="W->Z"):
            pdag = dag.to_pdag(conflicting)
        assert pdag.directed_edges == {("X", "Z"), ("Z", "W"), ("Y", "U")}
        assert dag.is_iequivalent(pdag.to_dag())

    def test_to_pdag_single_edge(self):
        dag = DAG([("X", "Y")])
        pdag = dag.to_pdag()

        # Expected edges in the PDAG
        expected_edges = {("X", "Y", "--")}
        # Check that all expected edges are present
        assert set(pdag.get_edges(data=True)) == expected_edges
        # Check that the PDAG has the correct number of nodes
        assert set(pdag.nodes()) == {"X", "Y"}
        # Check that there are no latent variables
        assert pdag.latents == set()

    def test_to_pdag_v_structure(self):
        dag = DAG([("X", "Y"), ("Z", "Y")])
        pdag = dag.to_pdag()

        # Expected edges in the PDAG
        expected_edges = {("X", "Y", "->"), ("Z", "Y", "->")}
        # Check that all expected edges are present
        assert set(pdag.get_edges(data=True)) == expected_edges
        # Check that the PDAG has the correct number of nodes
        assert set(pdag.nodes()) == {"X", "Y", "Z"}
        # Check that there are no latent variables
        assert pdag.latents == set()

    def test_to_pdag_multiple_edges_1(self):
        dag = DAG(
            [
                ("Z1", "X"),
                ("Z1", "Z3"),
                ("Z2", "Z3"),
                ("Z2", "Y"),
                ("Z3", "X"),
                ("Z3", "Y"),
                ("X", "W"),
                ("W", "Y"),
            ]
        )
        pdag = dag.to_pdag()

        # Expected edges in the PDAG
        expected_edges = {
            ("W", "Y", "->"),
            ("X", "W", "->"),
            ("Z3", "X", "->"),
            ("Z2", "Y", "->"),
            ("Z1", "X", "->"),
            ("Z1", "Z3", "->"),
            ("Z3", "Y", "->"),
            ("Z2", "Z3", "->"),
        }

        # Check that all expected edges are present
        assert set(pdag.get_edges(data=True)) == expected_edges
        # Check that the PDAG has the correct number of nodes
        assert set(pdag.nodes()) == {"Z1", "Z2", "X", "Y", "Z3", "W"}
        # Check that there are no latent variables
        assert pdag.latents == set()

    def test_to_pdag_multiple_edges_2(self):
        dag = DAG([("X", "Y"), ("Z", "Y"), ("Z", "X")])
        pdag = dag.to_pdag()

        # Expected edges in the PDAG
        expected_edges = {
            ("X", "Y", "--"),
            ("Y", "Z", "--"),
            ("X", "Z", "--"),
        }
        # Check that all expected edges are present
        assert set(pdag.get_edges(data=True)) == expected_edges
        # Check that the PDAG has the correct number of nodes
        assert set(pdag.nodes()) == {"X", "Y", "Z"}
        # Check that there are no latent variables
        assert pdag.latents == set()

    def test_minimal_dseparator(self):
        # Without latent variables

        dag1 = DAG([("A", "B"), ("B", "C")])
        assert dag1.minimal_dseparator(start="A", end="C") == {"B"}

        # {C, E} is also a minimal d-separator.
        dag2 = DAG([("A", "B"), ("B", "C"), ("C", "D"), ("A", "E"), ("E", "D")])
        assert dag2.minimal_dseparator(start="A", end="D") == {"B", "E"}

        dag3 = DAG([("B", "A"), ("B", "C"), ("A", "D"), ("D", "C"), ("A", "E"), ("C", "E")])
        assert dag3.minimal_dseparator(start="A", end="C") == {"B", "D"}

        # With latent variables

        dag_lat1 = DAG([("A", "B"), ("B", "C")], latents={"B"})
        assert dag_lat1.minimal_dseparator(start="A", end="C") is None

        dag_lat2 = DAG([("A", "D"), ("D", "B"), ("B", "C")], latents={"B"})
        assert dag_lat2.minimal_dseparator(start="A", end="C") == {"D"}

        dag_lat3 = DAG([("A", "B"), ("B", "D"), ("D", "C")], latents={"B"})
        assert dag_lat3.minimal_dseparator(start="A", end="C") == {"D"}

        dag_lat4 = DAG([("A", "B"), ("B", "C"), ("A", "D"), ("D", "C")], latents={"D"})
        assert dag_lat4.minimal_dseparator(start="A", end="C") is None

        dag_lat5 = DAG([("A", "B"), ("B", "C"), ("A", "D"), ("D", "E"), ("E", "C")], latents={"E"})
        assert dag_lat5.minimal_dseparator(start="A", end="C") == {"B", "D"}

        # Conditioning on the collider B opens A -> B <- D <- L -> C, which only the child D of the latent L blocks.
        dag_lat6 = DAG([("A", "B"), ("B", "C"), ("D", "B"), ("L", "D"), ("L", "C")], latents={"L"})
        assert dag_lat6.minimal_dseparator(start="A", end="C") == {"B", "D"}

        # Excluded nodes
        assert dag2.minimal_dseparator(start="A", end="D", exclude={"C"}) == {"B", "E"}
        assert dag2.minimal_dseparator(start="A", end="D", exclude={"B", "C"}) is None

    def test_copy(self):
        model = load_model("dagitty/m_bias")
        model_copy = model.copy()

        assert not (id(model) == id(model_copy))
        assert sorted(model.nodes()) == sorted(model_copy.nodes())
        assert sorted(model.edges()) == sorted(model_copy.edges())
        assert sorted(model.get_role_dict()) == sorted(model_copy.get_role_dict())

    @pytest.mark.skipif(
        not _check_soft_dependencies("daft-pgm", severity="none"), reason="execute only if required dependency present"
    )
    def test_to_daft(self):
        dag = DAG([("A", "C"), ("B", "C"), ("D", "A"), ("D", "B")])
        dag.to_daft(node_pos="circular")

        with pytest.raises(ValueError):
            dag.to_daft(node_pos="abcd")
        with pytest.raises(ValueError):
            dag.to_daft(node_pos={"A": (0, 2)})
        with pytest.raises(ValueError):
            dag.to_daft(node_pos=["random"])

        for layout in [
            "circular",
            "kamada_kawai",
            "planar",
            "random",
            "shell",
            "spring",
            #            "spectral", # TODO: Fails for latest networkx
            "spiral",
        ]:
            dag.to_daft(node_pos=layout)
            dag.to_daft(node_pos=layout, pgm_params={"observed_style": "inner"})
            dag.to_daft(
                node_pos=layout,
                edge_params={("A", "C"): {"label": 2}},
                node_params={"A": {"shape": "rectangle"}},
            )

    def test_random_dag(self):
        for i in range(10):
            n_nodes = 8
            edge_prob = np.random.uniform()
            dag = DAG.get_random(n_nodes=n_nodes, edge_prob=edge_prob)
            assert len(dag.nodes()) == n_nodes
            assert nx.is_directed_acyclic_graph(dag)
            assert len(dag.latents) == 0

            node_names = [
                "a",
                "aa",
                "aaa",
                "aaaa",
                "aaaaa",
                "aaaaaa",
                "aaaaaaa",
                "aaaaaaaa",
            ]
            original_node_names = list(node_names)
            dag = DAG.get_random(n_nodes=n_nodes, edge_prob=edge_prob, node_names=node_names)
            assert len(dag.nodes()) == n_nodes
            assert sorted(dag.nodes()) == node_names
            assert node_names == original_node_names
            assert nx.is_directed_acyclic_graph(dag)
            assert len(dag.latents) == 0

    def test_random_dag_fixed_n_edges(self):
        def assert_dag_props(dag, exp_nodes, exp_edges):
            assert len(dag.nodes()) == exp_nodes
            assert len(dag.edges()) == exp_edges
            assert nx.is_directed_acyclic_graph(dag)

        n_nodes = 8
        max_edges = n_nodes * (n_nodes - 1) // 2

        for n_edges in [0, 5, max_edges]:
            dag = DAG.get_random(n_nodes=n_nodes, n_edges=n_edges, rng=7)
            assert_dag_props(dag, n_nodes, n_edges)

        with pytest.raises(ValueError, match="Only one of n_edges or edge_prob can be specified"):
            DAG.get_random(n_nodes=n_nodes, n_edges=6, edge_prob=0.0, rng=11)

        node_names = [
            "a",
            "aa",
            "aaa",
            "aaaa",
            "aaaaa",
            "aaaaaa",
            "aaaaaaa",
            "aaaaaaaa",
        ]
        original_node_names = list(node_names)
        dag = DAG.get_random(
            n_nodes=n_nodes,
            n_edges=6,
            node_names=node_names,
            rng=11,
        )
        assert sorted(dag.nodes()) == node_names
        assert node_names == original_node_names
        assert_dag_props(dag, n_nodes, 6)

        dag = DAG.get_random(n_nodes=6, n_edges=4, latents=True, rng=3)
        assert isinstance(dag.latents, set)
        assert dag.latents.issubset(dag.nodes())
        assert_dag_props(dag, 6, 4)

        dag_a = DAG.get_random(n_nodes=5, n_edges=4, rng=42)
        dag_b = DAG.get_random(n_nodes=5, n_edges=4, rng=42)
        assert set(dag_a.edges()) == set(dag_b.edges())

        node_names = [f"X_{i}" for i in range(6)]
        dag = DAG.get_random(n_nodes=6, n_edges=15, node_names=node_names, rng=0)
        node_order = {node: idx for idx, node in enumerate(node_names)}
        assert any(node_order[u] > node_order[v] for u, v in dag.edges())

    def test_random_dag_fixed_n_edges_invalid(self):
        n_nodes = 5
        max_edges = n_nodes * (n_nodes - 1) // 2

        with pytest.raises(ValueError, match="Invalid n_edges="):
            DAG.get_random(n_nodes=n_nodes, n_edges=-1)

        with pytest.raises(ValueError, match="Invalid n_edges="):
            DAG.get_random(n_nodes=n_nodes, n_edges=max_edges + 1)

        with pytest.raises(ValueError, match="Length of node_names"):
            DAG.get_random(n_nodes=n_nodes, n_edges=3, node_names=["a", "b", "c"])

    def test_random_dag_edge_prob_default(self, caplog):
        with caplog.at_level("DEBUG", logger="pgmpy"):
            dag = DAG.get_random(n_nodes=5, n_edges=None, edge_prob=None, rng=13)

        assert len(dag.nodes()) == 5
        assert nx.is_directed_acyclic_graph(dag)
        assert any("Using default edge_prob=0.5" in msg for msg in caplog.messages)

    def test_edge_strength(self):
        linear_model = DagittyReader(string="dag{X -> Y [beta=0.4]; Z -> Y [beta=0.6]}").read()
        data = linear_model.simulate(n_samples=int(1e4))
        ci_test = Pearsonr(data=data)
        ci_test.run_test("X", "Y", ["Z"])
        expected_xy = ci_test.effect_size_

        ci_test.run_test("Z", "Y", ["X"])
        expected_zy = ci_test.effect_size_

        # Default call computes every edge, returns floats keyed by edge tuple,
        # and persists each value as a "strength" attribute on the graph edge.
        dag = DAG([("X", "Y"), ("Z", "Y")])
        strengths = dag.edge_strength(data)
        assert isinstance(strengths, dict)
        assert set(strengths.keys()) == {("X", "Y"), ("Z", "Y")}
        assert all(isinstance(v, float) for v in strengths.values())
        assert strengths[("X", "Y")] == pytest.approx(expected_xy, abs=5e-3)
        assert strengths[("Z", "Y")] == pytest.approx(expected_zy, abs=5e-3)
        assert dag.edges[("X", "Y")]["strength"] == pytest.approx(expected_xy, abs=5e-3)
        assert dag.edges[("Z", "Y")]["strength"] == pytest.approx(expected_zy, abs=5e-3)

        # Single-edge tuple input.
        single = DAG([("X", "Y"), ("Z", "Y")]).edge_strength(data, edges=("X", "Y"))
        assert set(single.keys()) == {("X", "Y")}
        assert single[("X", "Y")] == pytest.approx(expected_xy, abs=5e-3)

        # List-of-edges input.
        subset = DAG([("X", "Y"), ("Z", "Y")]).edge_strength(data, edges=[("X", "Y"), ("Z", "Y")])
        assert set(subset.keys()) == {("X", "Y"), ("Z", "Y")}
        assert subset[("X", "Y")] == pytest.approx(expected_xy, abs=5e-3)
        assert subset[("Z", "Y")] == pytest.approx(expected_zy, abs=5e-3)

        # Malformed `edges` parameter raises ValueError with a descriptive message.
        err_msg = "edges parameter must be either None, a 2-tuple (X, Y), or a list of 2-tuples"
        for bad_edges in [
            ("X", "Y", "extra"),
            [("X", "Y"), "invalid"],
            [("X", "Y"), ("Z", "Y", "extra")],
        ]:
            with pytest.raises(ValueError) as ctx:
                dag.edge_strength(data, edges=bad_edges)
            assert err_msg in str(ctx.value)

        # Edges incident on latent variables are silently skipped, both when
        # all edges are scored and when a subset is passed in explicitly.
        latent_dag = DAG([("X", "Y"), ("Z", "Y"), ("L", "X"), ("W", "Z")], latents={"L"})
        np.random.seed(42)
        n = 100
        latent_data = pd.DataFrame(
            {
                "W": np.random.normal(0, 1, n),
                "L": np.random.normal(0, 1, n),
                "X": np.random.normal(0, 1, n) + 0.5 * np.random.normal(0, 1, n),
                "Z": np.random.normal(0, 1, n) + 0.3 * np.random.normal(0, 1, n),
                "Y": np.random.normal(0, 1, n) + 0.4 * np.random.normal(0, 1, n) + 0.3 * np.random.normal(0, 1, n),
            }
        )
        latent_strengths = latent_dag.edge_strength(latent_data)
        assert ("L", "X") not in latent_strengths
        for edge in [("X", "Y"), ("Z", "Y"), ("W", "Z")]:
            assert edge in latent_strengths
        for v in latent_strengths.values():
            assert 0 <= v <= 1

        latent_subset = latent_dag.edge_strength(latent_data, edges=[("L", "X"), ("X", "Y"), ("W", "Z")])
        assert ("L", "X") not in latent_subset
        assert ("X", "Y") in latent_subset
        assert ("W", "Z") in latent_subset

    @pytest.mark.skipif(
        not _check_soft_dependencies("daft-pgm", severity="none"), reason="execute only if required dependency present"
    )
    def test_edge_strength_plotting(self):
        """to_daft requires precomputed strengths, supports custom labels,
        and still renders without strengths when not requested."""
        plot_dag = DAG([("A", "B"), ("C", "B")])
        with pytest.raises(ValueError) as ctx:
            plot_dag.to_daft(plot_edge_strength=True)
        assert "Edge strength plotting requested but strengths not found" in str(ctx.value)
        plot_dag.edges[("A", "B")]["strength"] = 0.123
        plot_dag.edges[("C", "B")]["strength"] = 0.456
        assert plot_dag.to_daft(plot_edge_strength=True) is not None
        assert DAG([("A", "B"), ("C", "B")]).to_daft() is not None

        labeled = DAG([("A", "B")])
        labeled.edges[("A", "B")]["strength"] = 0.789
        assert (
            labeled.to_daft(
                plot_edge_strength=True,
                edge_params={("A", "B"): {"label": "custom"}},
            )
            is not None
        )

    def test_hash(self):
        dag1 = load_model("dagitty/m_bias")
        dag2 = load_model("dagitty/m_bias")
        dag1 = dag1.without_role("exposures").without_role("outcomes")
        dag2 = dag2.without_role("exposures").without_role("outcomes")

        assert hash(dag1) == hash(dag2)

        dag1 = dag1.with_role("exposures", "E")
        assert hash(dag1) != hash(dag2)

        dag2 = dag2.with_role("exposures", "E")
        assert hash(dag1) == hash(dag2)

        dag1 = dag1.with_role("outcomes", "D")
        assert hash(dag1) != hash(dag2)

        dag2 = dag2.with_role("outcomes", "D")
        assert hash(dag1) == hash(dag2)

    def test_latents_with_role(self):
        self.dag1 = DAG(
            ebunch=[
                ("X", "Y"),
                ("A", "B"),
                ("B", "C"),
                ("C", "D"),
                ("D", "E"),
                ("E", "F"),
            ],
            latents=["A"],
            roles={"exposures": "X", "outcomes": "Y", "latents": "B"},
        )
        self.dag1.with_role(role="latents", variables="C", inplace=True)
        self.dag1.with_role(role="latents", variables=["D", "E"], inplace=True)
        self.dag1 = self.dag1.with_role(role="latents", variables="F", inplace=False)

        assert self.dag1.latents == {"A", "B", "C", "D", "E", "F"}
        assert set(self.dag1.get_role("latents")) == {"A", "B", "C", "D", "E", "F"}

        with pytest.raises(ValueError, match="Variable 'G' not found in the graph."):
            self.dag1.with_role(role="latents", variables="G", inplace=True)

    def test_latents_without_role(self):
        self.dag1 = DAG(
            ebunch=[
                ("X", "Y"),
                ("A", "B"),
                ("B", "C"),
                ("C", "D"),
                ("D", "E"),
                ("E", "F"),
            ],
            latents=["A", "B", "C"],
            roles={"exposures": "X", "outcomes": "Y", "latents": ("D", "E", "F")},
        )

        self.dag1.without_role(role="latents", variables="A", inplace=True)
        self.dag1.without_role(role="latents", variables=["B", "C"], inplace=True)
        self.dag1 = self.dag1.without_role(role="latents", variables="D", inplace=False)
        self.dag1 = self.dag1.without_role(role="latents", variables=["E", "F"], inplace=False)

        assert self.dag1.latents == set()
        assert set(self.dag1.get_role("latents")) == set()

    def test_get_stats(self):
        from pgmpy.example_models import load_model

        model = load_model("bnlearn/sachs")
        stats = model.get_stats()

        assert stats["n_nodes"] == 11
        assert stats["n_edges"] == 17
        assert stats["n_root_nodes"] == 2
        assert stats["n_leaf_nodes"] == 4
        assert stats["n_v_structures"] == 0
        assert stats["n_connected_components"] == 2
        assert stats["edge_density"] == pytest.approx(17 / (11 * 10 / 2), abs=5e-6)
        assert stats["avg_n_parents"] == pytest.approx(17 / 11, abs=5e-6)
        assert stats["max_n_parents"] == 3
        assert stats["n_latent_nodes"] == 0

        assert "n_exposures" not in stats
        assert "n_outcomes" not in stats
        assert "n_causal_paths" not in stats
        assert "n_direct_paths" not in stats
        assert "n_mediated_paths" not in stats
        assert "n_mediators" not in stats
        assert "n_confounding_paths" not in stats

        model.with_role("exposures", {"Raf"}, inplace=True)
        model.with_role("outcomes", {"Mek"}, inplace=True)
        stats = model.get_stats()
        assert stats["n_nodes"] == 11
        assert stats["n_edges"] == 17
        assert stats["n_root_nodes"] == 2
        assert stats["n_leaf_nodes"] == 4
        assert stats["n_v_structures"] == 0
        assert stats["n_connected_components"] == 2
        assert stats["edge_density"] == pytest.approx(17 / (11 * 10 / 2), abs=5e-6)
        assert stats["avg_n_parents"] == pytest.approx(17 / 11, abs=5e-6)
        assert stats["max_n_parents"] == 3
        assert stats["n_latent_nodes"] == 0

        assert stats["n_exposures"] == 1
        assert stats["n_outcomes"] == 1
        assert stats["n_causal_paths"] == 1
        assert stats["n_direct_paths"] == 1
        assert stats["n_mediated_paths"] == 0
        assert stats["n_mediators"] == 0
        assert stats["n_confounding_paths"] == 3

        dag_test = DAG(ebunch=[("D", "G"), ("I", "G"), ("G", "L"), ("I", "S")], roles={"exposures": "D"})
        stats = dag_test.get_stats()
        assert "n_causal_paths" not in stats

        dag_test2 = DAG(ebunch=[("D", "G"), ("I", "G"), ("G", "L"), ("I", "S")], roles={"outcomes": "L"})
        stats = dag_test2.get_stats()
        assert "n_causal_paths" not in stats


class TestDAGParser:
    def test_from_lavaan(self, tmp_path):
        model_str = """# %load model.lav
                       # measurement model
                         ind60 =~ x1 + x2 + x3
                         dem60 =~ y1 + y2 + y3 + y4
                         dem65 =~ y5 + y6 + y7 + y8
                       # regressions
                         dem60 ~ ind60
                         dem65 ~ ind60 + dem60
                       """
        model_from_str = LavaanReader(string=model_str).read()

        (tmp_path / "model.lav").write_text(model_str)
        model_from_file = DAG.load(tmp_path / "model.lav", filetype="lavaan")

        expected_edges = {
            ("ind60", "x1"),
            ("ind60", "x2"),
            ("ind60", "x3"),
            ("ind60", "dem60"),
            ("ind60", "dem65"),
            ("dem60", "dem65"),
            ("dem60", "y1"),
            ("dem60", "y2"),
            ("dem60", "y3"),
            ("dem60", "y4"),
            ("dem65", "y5"),
            ("dem65", "y6"),
            ("dem65", "y7"),
            ("dem65", "y8"),
        }

        expected_latents = {"dem60", "dem65", "ind60"}
        assert set(model_from_str.edges()) == expected_edges
        assert set(model_from_file.edges()) == expected_edges
        assert set(model_from_str.latents) == expected_latents
        assert set(model_from_file.latents) == expected_latents

        deprecated = DAG.from_lavaan(string="a ~ b", filename=tmp_path / "model.lav")
        assert set(deprecated.edges()) == expected_edges
        deprecated = DiscreteBayesianNetwork.from_lavaan(filename=tmp_path / "model.lav")
        assert type(deprecated) is DiscreteBayesianNetwork
        assert set(deprecated.latents) == expected_latents
        assert deprecated.to_lavaan() == str(LavaanWriter(deprecated))

    def test_from_lavaan_with_residual_correlation(self):
        model_str = """# %load model_with_residual_correlation.lav
                       # measurement model
                         ind60 =~ x1 + x2 + x3
                       # regressions
                         dem60 ~ 1 + ind60  # with an intercept
                       # residual correlations
                         y1 ~~ y5
                         y1 ~~ y1
                       """

        with pytest.warns(UserWarning, match=r"Residual correlations \[\('y1', 'y5'\)\] are ignored"):
            model_from_str = LavaanReader(string=model_str).read()
        expected_edges = {
            ("ind60", "x1"),
            ("ind60", "x2"),
            ("ind60", "x3"),
            ("ind60", "dem60"),
        }

        expected_latents = {"ind60"}
        assert set(model_from_str.edges()) == expected_edges
        assert set(model_from_str.latents) == expected_latents
        assert set(model_from_str.nodes()) == {"ind60", "x1", "x2", "x3", "dem60", "y1", "y5"}
        with pytest.raises(ParseException):
            LavaanReader(string="y ~ 0.5*x").read()

    def test_from_dagitty(self, tmp_path):
        model_str = """
            dag{
                smoking "carry matches" [e] ; cancer [o]
                smoking -> {"carry matches" -> cancer} smoking <-> coffee
            }"""
        model_from_str = DagittyReader(string=model_str).read()

        (tmp_path / "model.txt").write_text(model_str)
        model_from_file = DAG.load(tmp_path / "model.txt")

        expected_edges = {
            ("smoking", "cancer"),
            ("smoking", "carry matches"),
            ("carry matches", "cancer"),
            ("u_coffee_smoking", "coffee"),
            ("u_coffee_smoking", "smoking"),
        }

        expected_latents = {"u_coffee_smoking"}
        assert set(model_from_str.edges()) == expected_edges
        assert set(model_from_file.edges()) == expected_edges
        assert set(model_from_str.latents) == expected_latents
        assert set(model_from_file.latents) == expected_latents

        deprecated = DAG.from_dagitty(string="dag { a -> b }", filename=tmp_path / "model.txt")
        assert set(deprecated.edges()) == expected_edges
        deprecated = DiscreteBayesianNetwork.from_dagitty(filename=tmp_path / "model.txt")
        assert type(deprecated) is DiscreteBayesianNetwork
        assert set(deprecated.edges()) == expected_edges
        assert deprecated.to_dagitty() == str(DagittyWriter(deprecated))

    def test_from_dagitty_syntax(self):
        # Expected edges from dagitty 0.3.4: edges(dagitty(string))
        cases = {
            "a -> b": {("a", "b")},
            "a -> {b c}": {("a", "b"), ("a", "c")},
            "{a b} -> {c d}": {("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")},
            "{ {a b} -> c }": {("a", "c"), ("b", "c")},
            "dag\n{\na -> b\n}": {("a", "b")},
            "dag example { a -> b }": {("a", "b")},
            "pdag { a -> b }": {("a", "b")},
            "dag { a -> {b} }": {("a", "b")},
            "dag { a -> {b c} }": {("a", "b"), ("a", "c")},
            "dag { a -> {b c d} }": {("a", "b"), ("a", "c"), ("a", "d")},
            "dag { a -> {b c d e} }": {("a", "b"), ("a", "c"), ("a", "d"), ("a", "e")},
            "dag { {b} -> a }": {("b", "a")},
            "dag { {b c} -> a }": {("b", "a"), ("c", "a")},
            "dag { {b c d} -> a }": {("b", "a"), ("c", "a"), ("d", "a")},
            "dag { {b c d e} -> a }": {("b", "a"), ("c", "a"), ("d", "a"), ("e", "a")},
            "dag { a <- {b c d} }": {("b", "a"), ("c", "a"), ("d", "a")},
            "dag { {a b c} -> {d e f} }": {(u, v) for u in "abc" for v in "def"},
            "dag { a -> {b c d} -> e }": {("a", "b"), ("a", "c"), ("a", "d"), ("b", "e"), ("c", "e"), ("d", "e")},
            "dag { a -> {b c {d e} f} }": {("a", "b"), ("a", "c"), ("a", "d"), ("a", "e"), ("a", "f")},
            "dag { a -> {b {c d}} }": {("a", "b"), ("a", "c"), ("a", "d")},
            "dag { {a b -> c} }": {("b", "c")},
            "dag { {a {b {c d} e} f} -> g }": {(u, "g") for u in "abcdef"},
            "dag { a -> {b -> {c d} -> e} -> f }": {("a", v) for v in "bcde"}
            | {("b", "c"), ("b", "d"), ("c", "e"), ("d", "e")}
            | {(u, "f") for u in "bcde"},
            "dag { {b c d} }": set(),
            "dag { X -> {A->B} }": {("A", "B"), ("X", "A"), ("X", "B")},
            "dag { X\n -> {Y\n Z} }": {("X", "Y"), ("X", "Z")},
            'dag { X -> "-" }': {("X", "-")},
            'dag { "A," -> A }': {("A,", "A")},
            'dag { "a\\"b" -> c }': {('a"b', "c")},
            "dag { x -> {beta y} }": {("x", "beta"), ("x", "y")},
            "dag { x -> {} }": set(),
        }
        for string, expected_edges in cases.items():
            dag = DagittyReader(string=string).read()
            assert type(dag) is DAG
            assert set(dag.edges()) == expected_edges
        assert set(DagittyReader(string="dag { {b c d} }").read().nodes()) == {"b", "c", "d"}
        assert set(DagittyReader(string="dag example { a -> b }").read().nodes()) == {"a", "b"}
        assert set(DagittyReader(string="dag { x -> {} }").read().nodes()) == {"x"}
        assert DagittyReader(string="dag { X -> {Y [latent] Z} }").read().latents == {"Y"}
        assert DagittyReader(string="dag { X [latent] A [Latent] B [l] C [latents] }").read().latents == {"X", "B"}
        assert set(DagittyReader(string="dag { a -> {b, c} }").read().edges()) == {("a", "b"), ("a", "c")}

        latent_cases = {
            "dag { x -> {a <-> b} }": {("x", "a"), ("x", "b"), ("u_a_b", "a"), ("u_a_b", "b")},
            "dag { {a <-> b} -> c }": {("a", "c"), ("b", "c"), ("u_a_b", "a"), ("u_a_b", "b")},
            "dag { a_b <-> c; a <-> b_c }": {
                ("u_a_b_c", "a_b"),
                ("u_a_b_c", "c"),
                ("u_a_b_c_2", "a"),
                ("u_a_b_c_2", "b_c"),
            },
        }
        for string, expected_edges in latent_cases.items():
            assert set(DagittyReader(string=string).read().edges()) == expected_edges

        lgbn = DagittyReader(
            string='dag { Y <- X [beta=2] a -> b -> c [beta=3] X -> {Z W} [beta=".5"] "A] B -> C" -> Y [beta=1] }'
        ).read()
        coefficients = {}
        for cpd in lgbn.cpds:
            for parent, coefficient in zip(cpd.evidence, cpd.beta[1:]):
                coefficients[(parent, cpd.variable)] = coefficient
        assert coefficients == {
            ("X", "Y"): 2,
            ("A] B -> C", "Y"): 1,
            ("a", "b"): 3,
            ("b", "c"): 3,
            ("X", "Z"): 0.5,
            ("X", "W"): 0.5,
        }

        for string, token in (("dag { a -- b }", "--"), ("dag { a >> b }", ">>")):
            with pytest.raises(ValueError, match=f"'{token}'"):
                DagittyReader(string=string).read()
        for string, graph_type in (("mag { a <-> b b -> c }", "mag"), ("PAG { a @-> b }", "pag")):
            with pytest.raises(ValueError, match=f"dagitty {graph_type} graphs are not supported"):
                DagittyReader(string=string).read()

    def test_from_dagitty_isolated_nodes(self):
        dag1 = DagittyReader(string="dag { A -> B C D -> E F G H} ").read()
        dag2 = DagittyReader(string="dag { A }").read()
        assert set(dag1.nodes()) == {"A", "B", "C", "D", "E", "F", "G", "H"}
        assert set(dag2.nodes()) == {"A"}
        assert set(dag1.edges()) == {("A", "B"), ("D", "E")}
        assert set(dag2.edges()) == set()

    def test_from_daggitty_single_line_with_group_of_vars(self):
        dag = DagittyReader(string='dag{ bb="0,0,1,1" X [l, pos="-1.228,-1.145"] X-> {Y Z}  Z ->A ->B <- C}').read()
        assert set(dag.edges()) == {("X", "Z"), ("X", "Y"), ("Z", "A"), ("A", "B"), ("C", "B")}
        assert set(dag.latents) == {"X"}

    def test_from_dagitty_multiline_with_display_info(self):
        dag = DagittyReader(
            string="""
                dag {
                bb="-1.728,-4.67,2.587,4.156"
                123 [u,pos="2.087,3.420"]
                X.1 [pos="-1.228,-1.145"]
                Y [pos="-0.725,-3.934",outcome]
                Z [latent, pos="-0.135,1.659"]
                X.1 -> Y [pos="-0.300,-0.082"]
                X.1 -> Z
                Z -> 123
                }
        """
        ).read()
        # Expected edges and roles from dagitty 0.3.4: edges(g), latents(g), outcomes(g)
        assert set(dag.edges()) == {("X.1", "Y"), ("X.1", "Z"), ("Z", "123")}
        assert set(dag.latents) == {"Z", "123"}
        assert dag.get_role("outcomes") == ["Y"]

    def test_from_dagitty_empty(self):
        dag1 = DagittyReader(
            string="""
                dag {

                }
            """
        ).read()
        dag2 = DagittyReader(string="""dag { }""").read()
        dag = DAG()
        assert dag1 == dag
        assert dag2 == dag


class TestDAGMoralization:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.graph = DAG()
        self.graph.add_edges_from([("diff", "grade"), ("intel", "grade")])

    def test_get_parents(self):
        assert sorted(self.graph.get_parents("grade")) == ["diff", "intel"]

    def test_moralize(self):
        moral_graph = self.graph.moralize()
        assert hf.recursive_sorted(moral_graph.edges()) == [["diff", "grade"], ["diff", "intel"], ["grade", "intel"]]

    def test_moralize_disconnected(self):
        graph_copy = self.graph.copy()
        graph_copy.add_node("disconnected")
        moral_graph = graph_copy.moralize()
        assert hf.recursive_sorted(moral_graph.edges()) == [["diff", "grade"], ["diff", "intel"], ["grade", "intel"]]
        assert sorted(moral_graph.nodes()) == ["diff", "disconnected", "grade", "intel"]

    def test_get_children(self):
        assert sorted(self.graph.get_children("diff")) == ["grade"]

    def test_get_spouses(self):
        # Spouses in a DAG are co-parents: the other parents of one's children.
        dag = DAG([("x", "y"), ("z", "y"), ("y", "w"), ("y", "v"), ("u", "w"), ("s", "v")])
        assert dag.get_spouses("x") == {"z"}  # x and z co-parent y
        assert dag.get_spouses("y") == {"u", "s"}  # via children w (parent u) and v (parent s)
        assert dag.get_spouses("u") == {"y"}  # u and y co-parent w
        assert dag.get_spouses("w") == set()  # w has no children -> no co-parents

    def test_get_parents_children_iterable(self):
        dag = DAG([("A", "C"), ("B", "C"), ("C", "D")])
        # single node -> list (backward-compatible)
        assert isinstance(dag.get_parents("C"), list)
        assert sorted(dag.get_parents("C")) == ["A", "B"]
        assert sorted(dag.get_children("C")) == ["D"]
        # an iterable of nodes -> union (set)
        assert dag.get_parents(["C", "D"]) == {"A", "B", "C"}
        assert dag.get_children({"A", "B"}) == {"C"}  # set input is a collection
        # a tuple is a single node (DBN-style nodes), not a collection
        tdag = DAG([(("A", 0), ("B", 1))])
        assert tdag.get_parents(("B", 1)) == [("A", 0)]


class TestDoOperator:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.g1 = DAG([("X", "A"), ("A", "Y"), ("A", "B")])
        self.g2 = DAG([("X", "A"), ("A", "Y"), ("A", "B"), ("Z", "Y")])

    def test_do(self):
        dag_do_x = self.g1.do("A")
        assert set(dag_do_x.nodes()) == set(self.g1.nodes())
        assert sorted(list(dag_do_x.edges())) == [("A", "B"), ("A", "Y")]

        dag_do_x = self.g2.do(["A", "Y"])
        assert set(dag_do_x.nodes()) == set(self.g2.nodes())
        assert sorted(list(dag_do_x.edges())) == [("A", "B")]
        # a set is a collection too; the original graph is left untouched
        assert sorted(self.g2.do({"A", "Y"}).edges()) == [("A", "B")]
        assert sorted(self.g2.edges()) == [("A", "B"), ("A", "Y"), ("X", "A"), ("Z", "Y")]

        # inplace=True mutates and returns the same object
        g = self.g1.copy()
        assert g.do("A", inplace=True) is g
        assert sorted(g.edges()) == [("A", "B"), ("A", "Y")]

        # a tuple is a single (hashable) node, not a collection -- same convention as `get_parents`
        tdag = DAG([("X", ("A", 0)), (("A", 0), "Y")])
        assert sorted(tdag.do(("A", 0)).edges()) == [(("A", 0), "Y")]
        # any other hashable scalar is a single node as well
        ndag = DAG([(np.int64(0), np.int64(1))])
        assert list(ndag.do(np.int64(1)).edges()) == []

        # a node not in the graph raises
        with pytest.raises(ValueError):
            self.g1.do("Q")


class TestDAGConversion:
    """Test for DAG to_lavaan and to_dagitty conversion methods"""

    def test_to_lavaan_simple_dag(self):
        """Test conversion of simple DAG to lavaan syntax"""
        dag = DAG([("X", "Y"), ("Z", "Y")])
        result = str(LavaanWriter(dag))
        expected = "Y ~ X + Z"
        assert result == expected
        assert str(LavaanWriter(DAG([(".x1", "x_"), ("x.y_z", "x_")]))) == "x_ ~ .x1 + x.y_z"
        for name in ("1x", "_x", ".1", "x y"):
            with pytest.raises(ValueError, match="lavaan can't read the node names"):
                str(LavaanWriter(DAG([(name, "Y")])))

    def test_to_lavaan_chain_dag(self):
        """Test conversion of chain DAG to lavaan syntax"""
        dag = DAG([("A", "B"), ("B", "C")])
        result = str(LavaanWriter(dag))
        expected = "B ~ A\nC ~ B"
        assert result == expected

    def test_to_lavaan_complex_dag(self):
        """Test conversion of complex DAG to lavaan syntax"""
        dag = DAG([("A", "C"), ("B", "C"), ("C", "D"), ("A", "D")])
        result = str(LavaanWriter(dag))
        expected = "C ~ A + B\nD ~ A + C"
        assert result == expected

    def test_to_lavaan_empty_dag(self):
        """Test conversion of empty DAG to lavaan syntax"""
        dag = DAG()
        result = str(LavaanWriter(dag))
        assert result == ""

    def test_to_lavaan_isolated_nodes(self):
        """Test lavaan conversion with isolated nodes (no edges)"""
        dag = DAG()
        dag.add_nodes_from(["A", "B", "C"])
        result = str(LavaanWriter(dag))
        assert result == ""  # No edges = no lavaan equations

    def test_to_lavaan_disconnected_components(self):
        """Test lavaan conversion with disconnected components"""
        dag = DAG([("A", "B"), ("C", "D")])
        result = str(LavaanWriter(dag))
        expected = "B ~ A\nD ~ C"
        assert result == expected

    def test_to_dagitty_simple_dag(self):
        """Test conversion of simple DAG to dagitty syntax"""
        dag = DAG([("X", "Y"), ("Z", "Y")])
        result = str(DagittyWriter(dag))
        expected = "dag {\nX -> Y\nZ -> Y\n}"
        assert result == expected

    def test_to_dagitty_chain_dag(self):
        """Test conversion of chain DAG to dagitty syntax"""
        dag = DAG([("A", "B"), ("B", "C")])
        result = str(DagittyWriter(dag))
        expected = "dag {\nA -> B\nB -> C\n}"
        assert result == expected

    def test_to_dagitty_complex_dag(self):
        """Test conversion of complex DAG to dagitty syntax"""
        dag = DAG([("A", "C"), ("B", "C"), ("C", "D"), ("A", "D")])
        result = str(DagittyWriter(dag))
        expected = "dag {\nA -> C\nA -> D\nB -> C\nC -> D\n}"
        assert result == expected

    def test_to_dagitty_empty_dag(self):
        """Test conversion of empty DAG to dagitty syntax"""
        dag = DAG()
        result = str(DagittyWriter(dag))
        expected = "dag {\n}"
        assert result == expected

    def test_to_dagitty_isolated_nodes(self):
        """Test dagitty conversion with isolated nodes"""
        dag = DAG()
        dag.add_nodes_from(["A", "B", "C"])
        dag.add_edge("A", "B")
        result = str(DagittyWriter(dag))
        expected = "dag {\nA -> B\nC\n}"
        assert result == expected

        dag = DAG([("A", "B"), ("C", "B")], latents={"C"}, exposures={"A"}, outcomes={"B"})
        dag.add_nodes_from(["D", "E"])
        dag = dag.with_role(role="latents", variables=["E"])
        expected = "dag {\nA [exposure]\nB [outcome]\nC [latent]\nE [latent]\nA -> B\nC -> B\nD\n}"
        assert str(DagittyWriter(dag)) == expected

    def test_to_dagitty_only_isolated_nodes(self):
        """Test dagitty conversion with only isolated nodes"""
        dag = DAG()
        dag.add_nodes_from(["A", "B", "C"])
        result = str(DagittyWriter(dag))
        expected = "dag {\nA\nB\nC\n}"
        assert result == expected

    def test_to_dagitty_disconnected_components(self):
        """Test dagitty conversion with disconnected components"""
        dag = DAG([("A", "B"), ("C", "D")])
        dag.add_node("E")  # Isolated node
        result = str(DagittyWriter(dag))
        expected = "dag {\nA -> B\nC -> D\nE\n}"
        assert result == expected

    def test_to_admg(self):
        # Front-door graph.
        dag = DAG([("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y")], latents={"U"}, exposures={"X"}, outcomes={"Y"})
        expected = ADMG(
            edge_list=[("X", "M", "->"), ("M", "Y", "->"), ("X", "Y", "<>")], exposures={"X"}, outcomes={"Y"}
        )
        assert dag.to_admg() == expected

        # Without latents every edge and isolated node is kept.
        dag = DAG([("A", "B"), ("B", "C")])
        dag.add_node("D")
        expected = ADMG(edge_list=[("A", "B", "->"), ("B", "C", "->")])
        expected.add_node("D")
        assert dag.to_admg() == expected

        edges = [
            # latent mediator: X -> L -> Y becomes X -> Y
            ("X", "L"),
            ("L", "Y"),
            # latent collider: P -> C <- Q adds no edge between P and Q, but C -> Z gives P -> Z and Q -> Z
            ("P", "C"),
            ("Q", "C"),
            ("C", "Z"),
            # the latent chain U1 -> U2 -> A with U1 -> B confounds A and B, and so does V: a single A <> B,
            # alongside the direct A -> B
            ("U1", "U2"),
            ("U2", "A"),
            ("U1", "B"),
            ("V", "A"),
            ("V", "B"),
            ("A", "B"),
            # a latent with three observed children confounds every pair of them
            ("W", "B"),
            ("W", "D"),
            ("W", "E"),
        ]
        dag = DAG(edges, latents={"L", "C", "U1", "U2", "V", "W"})
        expected = ADMG(
            edge_list=[
                ("X", "Y", "->"),
                ("P", "Z", "->"),
                ("Q", "Z", "->"),
                ("A", "B", "->"),
                ("A", "B", "<>"),
                ("B", "D", "<>"),
                ("B", "E", "<>"),
                ("D", "E", "<>"),
            ]
        )
        assert dag.to_admg() == expected

    def test_numeric_node_names(self):
        """Test conversion with numeric node names"""
        dag = DAG([(1, 2), (3, 2)])

        with pytest.raises(ValueError, match=r"lavaan can't read the node names \['1', '2', '3'\]"):
            str(LavaanWriter(dag))

        dagitty_result = str(DagittyWriter(dag))
        expected_dagitty = "dag {\n1 -> 2\n3 -> 2\n}"
        assert dagitty_result == expected_dagitty

    def test_mixed_node_name_types(self):
        """Test conversion with mixed node name types"""
        dag = DAG([("A", 1), (2, "B"), (1, 2)])

        with pytest.raises(ValueError, match=r"lavaan can't read the node names \['1', '2'\]"):
            str(LavaanWriter(dag))

        dagitty_result = str(DagittyWriter(dag))
        expected_dagitty = "dag {\n1 -> 2\n2 -> B\nA -> 1\n}"
        assert dagitty_result == expected_dagitty

    def test_special_character_node_names(self):
        """Test conversion with special characters in node names"""
        dag = DAG([("node_1", "node_2"), ("var-3", "node_2")])

        with pytest.raises(ValueError, match=r"lavaan can't read the node names \['var-3'\]"):
            str(LavaanWriter(dag))

        dagitty_result = str(DagittyWriter(dag))
        expected_dagitty = 'dag {\nnode_1 -> node_2\n"var-3" -> node_2\n}'
        assert dagitty_result == expected_dagitty

        dag = DAG([('say "hi"', "b"), ("A] B -> C", "b")])
        dagitty_result = str(DagittyWriter(dag))
        assert dagitty_result == 'dag {\n"A] B -> C" -> b\n"say \\"hi\\"" -> b\n}'
        assert set(DagittyReader(string=dagitty_result).read().edges()) == set(dag.edges())

    def test_tuple_node_names(self):
        """Test conversion with tuple node names (hashable objects)"""
        dag = DAG([((1, 2), (3, 4)), ((5, 6), (3, 4))])

        with pytest.raises(ValueError, match="lavaan can't read the node names"):
            str(LavaanWriter(dag))

        dagitty_result = str(DagittyWriter(dag))
        expected_dagitty = 'dag {\n"(1, 2)" -> "(3, 4)"\n"(5, 6)" -> "(3, 4)"\n}'
        assert dagitty_result == expected_dagitty

    def test_deterministic_output(self):
        """Test that output is deterministic (consistent ordering)"""
        # Create same DAG multiple times with different edge order
        dag1 = DAG([("Z", "Y"), ("X", "Y"), ("A", "B")])
        dag2 = DAG([("A", "B"), ("X", "Y"), ("Z", "Y")])

        assert str(LavaanWriter(dag1)) == str(LavaanWriter(dag2))
        assert str(DagittyWriter(dag1)) == str(DagittyWriter(dag2))

    def test_single_node_no_edges(self):
        """Test with single node and no edges"""
        dag = DAG()
        dag.add_node("A")

        lavaan_result = str(LavaanWriter(dag))
        assert lavaan_result == ""

        dagitty_result = str(DagittyWriter(dag))
        expected_dagitty = "dag {\nA\n}"
        assert dagitty_result == expected_dagitty

    def test_self_loops_prevention(self):
        """Test that self-loops are prevented (DAG constraint)"""
        # This should raise an error when creating the DAG
        with pytest.raises(ValueError, match="Cycles are not allowed"):
            DAG([("A", "A")])

    def test_large_dag(self):
        """Test with a larger DAG to ensure scalability"""
        edges = [(f"X{i}", f"X{i + 1}") for i in range(10)]
        edges.extend([("X0", "X5"), ("X2", "X7")])
        dag = DAG(edges)

        lavaan_result = str(LavaanWriter(dag))
        dagitty_result = str(DagittyWriter(dag))

        # Basic checks
        assert isinstance(lavaan_result, str)
        assert isinstance(dagitty_result, str)
        assert len(lavaan_result) > 0
        assert dagitty_result.startswith("dag {")
        assert dagitty_result.endswith("}")

    def test_round_trip_node_preservation(self):
        """Test that all nodes are preserved in some form"""
        # Test with disconnected components and isolated nodes
        dag = DAG([("A", "B"), ("C", "D")])
        dag.add_nodes_from(["E", "F"])  # Isolated nodes

        # For dagitty, all nodes should appear
        dagitty_result = str(DagittyWriter(dag))
        for node in dag.nodes():
            assert str(node) in dagitty_result

        # For lavaan, only nodes with edges appear
        lavaan_result = str(LavaanWriter(dag))
        assert "B" in lavaan_result  # Has parents
        assert "D" in lavaan_result  # Has parents
        # E and F are isolated, so they won't appear in lavaan

    def test_empty_string_vs_empty_structure(self):
        """Test difference between empty DAG and DAG with no edges"""
        # Completely empty DAG
        empty_dag = DAG()
        assert str(LavaanWriter(empty_dag)) == ""
        assert str(DagittyWriter(empty_dag)) == "dag {\n}"

        # DAG with nodes but no edges
        nodes_only_dag = DAG()
        nodes_only_dag.add_nodes_from(["A", "B"])
        assert str(LavaanWriter(nodes_only_dag)) == ""
        assert str(DagittyWriter(nodes_only_dag)) == "dag {\nA\nB\n}"

    def test_complex_multi_parent_structure(self):
        """Test with nodes having multiple parents"""
        dag = DAG(
            [
                ("A", "E"),
                ("B", "E"),
                ("C", "E"),
                ("D", "E"),  # E has 4 parents
                ("E", "F"),
                ("E", "G"),  # E has 2 children
                ("X", "Y"),  # Separate component
            ]
        )

        lavaan_result = str(LavaanWriter(dag))
        assert "E ~ A + B + C + D" in lavaan_result
        assert "F ~ E" in lavaan_result
        assert "G ~ E" in lavaan_result
        assert "Y ~ X" in lavaan_result

        dagitty_result = str(DagittyWriter(dag))
        assert "A -> E" in dagitty_result
        assert "B -> E" in dagitty_result
        assert "C -> E" in dagitty_result
        assert "D -> E" in dagitty_result
        assert "E -> F" in dagitty_result
        assert "E -> G" in dagitty_result
        assert "X -> Y" in dagitty_result

    def test_r_compatibility_note(self):
        """Test that node names with spaces/special chars work as documented"""
        # Node names with spaces (should work but may need quoting in R)
        dag_spaces = DAG([("node with spaces", "target")])
        with pytest.raises(ValueError, match=r"lavaan can't read the node names \['node with spaces'\]"):
            str(LavaanWriter(dag_spaces))
        dagitty_result = str(DagittyWriter(dag_spaces))

        assert 'dag {\n"node with spaces" -> target\n}' == dagitty_result
        assert set(DagittyReader(string=dagitty_result).read().nodes()) == {"node with spaces", "target"}

    def test_unicode_support(self):
        """Test that unicode characters in node names are supported"""
        dag_unicode = DAG([("α", "β"), ("γ", "β")])
        with pytest.raises(ValueError, match="lavaan can't read the node names"):
            str(LavaanWriter(dag_unicode))
        dagitty_result = str(DagittyWriter(dag_unicode))

        assert 'dag {\n"α" -> "β"\n"γ" -> "β"\n}' == dagitty_result

    def test_complex_dagitty_model(self):
        """Test with complex real-world model from Sebastiani et al. 2005"""
        # Use the exact Sebastiani et al. 2005 model from dagitty.net
        sebastiani_model = """dag {
ADCY9.8 [pos="2.198,9.855"]
ANXA2.11 [pos="0.105,12.599"]
ANXA2.12 [pos="-1.329,13.465"]
ANXA2.13 [pos="1.437,15.415"]
ANXA2.5 [pos="-3.410,11.227"]
ANXA2.7 [pos="-1.418,9.206"]
ANXA2.8 [pos="3.987,20.108"]
BMP6 [pos="-1.985,4.558"]
BMP6.10 [pos="-3.086,2.250"]
BMP6.11 [pos="-1.179,-0.789"]
BMP6.12 [pos="-2.382,-7.072"]
BMP6.13 [pos="-3.207,-4.786"]
BMP6.14 [pos="-4.254,-6.607"]
BMP6.9 [pos="-2.416,-2.349"]
CAT [pos="4.501,12.816"]
CSF2.3 [pos="2.509,-8.195"]
CSF2.4 [pos="-1.283,-8.195"]
ECE1.12 [pos="1.202,8.772"]
ECE1.13 [pos="-0.280,7.260"]
EDN1.10 [pos="-0.282,22.274"]
EDN1.3 [exposure,pos="-2.643,16.642"]
EDN1.9 [pos="-4.064,21.051"]
EDNI1.6 [pos="1.697,21.769"]
EDNI1.7 [outcome,pos="-1.234,18.664"]
MET.5 [pos="4.320,3.489"]
MET.6 [pos="3.562,11.155"]
SELP.12 [pos="3.144,5.234"]
SELP.14 [pos="3.655,-1.126"]
SELP.17 [pos="-1.367,3.939"]
SELP.22 [pos="-0.481,2.644"]
Stroke [pos="1.418,3.285"]
TGFBR3.10 [pos="2.902,-3.702"]
TGFBR3.2 [pos="1.355,-2.058"]
TGFBR3.7 [pos="4.445,-7.336"]
TGFBR3.8 [pos="-0.092,-5.524"]
TGFBR3.9 [pos="1.494,-6.462"]
ANXA2.12 -> ANXA2.11
ANXA2.12 -> ANXA2.13
ANXA2.12 -> ANXA2.5
ANXA2.12 -> ANXA2.7
ANXA2.13 -> ANXA2.11
ANXA2.7 -> ANXA2.11
ANXA2.7 -> ANXA2.5
ANXA2.8 -> ADCY9.8
ANXA2.8 -> ANXA2.13
ANXA2.8 -> BMP6
ANXA2.8 -> CAT
ANXA2.8 -> ECE1.12
ANXA2.8 -> EDN1.3
ANXA2.8 -> EDNI1.6
BMP6 -> BMP6.10
BMP6.10 -> BMP6.11
BMP6.10 -> BMP6.13
BMP6.11 -> BMP6.9
BMP6.13 -> BMP6.12
BMP6.13 -> BMP6.9
BMP6.14 -> BMP6.12
CAT -> MET.5
CSF2.3 -> CSF2.4
ECE1.12 -> ECE1.13
ECE1.13 -> SELP.17
EDN1.10 -> EDNI1.7
EDN1.3 -> ANXA2.12
EDN1.3 -> EDNI1.7
EDN1.9 -> BMP6.14
EDN1.9 -> EDN1.10
EDN1.9 -> EDN1.3
EDNI1.6 -> EDN1.10
EDNI1.6 -> EDNI1.7
MET.5 -> MET.6
MET.5 -> SELP.14
MET.5 -> TGFBR3.7
MET.6 -> SELP.12
SELP.17 -> SELP.22
Stroke -> ADCY9.8
Stroke -> BMP6.10
Stroke -> BMP6.11
Stroke -> BMP6.12
Stroke -> BMP6.13
Stroke -> CSF2.4
Stroke -> ECE1.12
Stroke -> ECE1.13
Stroke -> MET.5
Stroke -> MET.6
Stroke -> SELP.12
Stroke -> SELP.14
Stroke -> SELP.22
Stroke -> TGFBR3.10
Stroke -> TGFBR3.8
TGFBR3.10 -> TGFBR3.2
TGFBR3.10 -> TGFBR3.9
TGFBR3.2 -> TGFBR3.9
TGFBR3.7 -> CSF2.3
TGFBR3.7 -> TGFBR3.10
TGFBR3.8 -> TGFBR3.2
TGFBR3.8 -> TGFBR3.9
}"""

        dag = DagittyReader(string=sebastiani_model).read()

        # Test basic properties
        assert len(dag.nodes()) == 36  # All node variables
        assert len(dag.edges()) == 60  # Exact number of edges in this complex model
        result_dagitty = str(DagittyWriter(dag))

        assert result_dagitty.startswith("dag {")
        assert result_dagitty.endswith("}")

        for node in dag.nodes():
            assert str(node) in result_dagitty

        for parent, child in dag.edges():
            edge_str = f"{parent} -> {child}"
            assert edge_str in result_dagitty

        # Convert to lavaan and test structure
        result_lavaan = str(LavaanWriter(dag))

        # Should have many regression equations (one for each non root node)
        lavaan_lines = result_lavaan.strip().split("\n")
        assert len(lavaan_lines) > 20  # many equations for this model

        for line in lavaan_lines:
            assert " ~ " in line
            parts = line.split(" ~ ")
            assert len(parts) == 2
            assert len(parts[0].strip()) > 0  # Nonempty dependent variable
            assert len(parts[1].strip()) > 0  # Nonempty predictors

    def test_round_trip_dagitty_conversion(self):
        """Test round-trip conversion: dagitty -> DAG -> dagitty matches original structure"""
        original_dagitty = """dag {
A [pos="0,0"]
B [pos="1,0"]
C [pos="2,0"]
D [pos="1,1"]
A -> B
B -> C
A -> D
D -> C
}"""

        dag = DagittyReader(string=original_dagitty).read()

        result_dagitty = str(DagittyWriter(dag))
        dag_roundtrip = DagittyReader(string=result_dagitty).read()

        assert set(dag.nodes()) == set(dag_roundtrip.nodes())
        assert set(dag.edges()) == set(dag_roundtrip.edges())

        assert "A -> B" in result_dagitty
        assert "B -> C" in result_dagitty
        assert "A -> D" in result_dagitty
        assert "D -> C" in result_dagitty

    def test_sebastiani_round_trip_comparison(self):
        """Test that Sebastiani model round-trip preserves graph structure exactly"""
        sebastiani_model = """dag {
ADCY9.8 [pos="2.198,9.855"]
ANXA2.11 [pos="0.105,12.599"]
ANXA2.12 [pos="-1.329,13.465"]
ANXA2.13 [pos="1.437,15.415"]
ANXA2.5 [pos="-3.410,11.227"]
ANXA2.7 [pos="-1.418,9.206"]
ANXA2.8 [pos="3.987,20.108"]
BMP6 [pos="-1.985,4.558"]
BMP6.10 [pos="-3.086,2.250"]
BMP6.11 [pos="-1.179,-0.789"]
BMP6.12 [pos="-2.382,-7.072"]
BMP6.13 [pos="-3.207,-4.786"]
BMP6.14 [pos="-4.254,-6.607"]
BMP6.9 [pos="-2.416,-2.349"]
CAT [pos="4.501,12.816"]
CSF2.3 [pos="2.509,-8.195"]
CSF2.4 [pos="-1.283,-8.195"]
ECE1.12 [pos="1.202,8.772"]
ECE1.13 [pos="-0.280,7.260"]
EDN1.10 [pos="-0.282,22.274"]
EDN1.3 [exposure,pos="-2.643,16.642"]
EDN1.9 [pos="-4.064,21.051"]
EDNI1.6 [pos="1.697,21.769"]
EDNI1.7 [outcome,pos="-1.234,18.664"]
MET.5 [pos="4.320,3.489"]
MET.6 [pos="3.562,11.155"]
SELP.12 [pos="3.144,5.234"]
SELP.14 [pos="3.655,-1.126"]
SELP.17 [pos="-1.367,3.939"]
SELP.22 [pos="-0.481,2.644"]
Stroke [pos="1.418,3.285"]
TGFBR3.10 [pos="2.902,-3.702"]
TGFBR3.2 [pos="1.355,-2.058"]
TGFBR3.7 [pos="4.445,-7.336"]
TGFBR3.8 [pos="-0.092,-5.524"]
TGFBR3.9 [pos="1.494,-6.462"]
ANXA2.12 -> ANXA2.11
ANXA2.12 -> ANXA2.13
ANXA2.12 -> ANXA2.5
ANXA2.12 -> ANXA2.7
ANXA2.13 -> ANXA2.11
ANXA2.7 -> ANXA2.11
ANXA2.7 -> ANXA2.5
ANXA2.8 -> ADCY9.8
ANXA2.8 -> ANXA2.13
ANXA2.8 -> BMP6
ANXA2.8 -> CAT
ANXA2.8 -> ECE1.12
ANXA2.8 -> EDN1.3
ANXA2.8 -> EDNI1.6
BMP6 -> BMP6.10
BMP6.10 -> BMP6.11
BMP6.10 -> BMP6.13
BMP6.11 -> BMP6.9
BMP6.13 -> BMP6.12
BMP6.13 -> BMP6.9
BMP6.14 -> BMP6.12
CAT -> MET.5
CSF2.3 -> CSF2.4
ECE1.12 -> ECE1.13
ECE1.13 -> SELP.17
EDN1.10 -> EDNI1.7
EDN1.3 -> ANXA2.12
EDN1.3 -> EDNI1.7
EDN1.9 -> BMP6.14
EDN1.9 -> EDN1.10
EDN1.9 -> EDN1.3
EDNI1.6 -> EDN1.10
EDNI1.6 -> EDNI1.7
MET.5 -> MET.6
MET.5 -> SELP.14
MET.5 -> TGFBR3.7
MET.6 -> SELP.12
SELP.17 -> SELP.22
Stroke -> ADCY9.8
Stroke -> BMP6.10
Stroke -> BMP6.11
Stroke -> BMP6.12
Stroke -> BMP6.13
Stroke -> CSF2.4
Stroke -> ECE1.12
Stroke -> ECE1.13
Stroke -> MET.5
Stroke -> MET.6
Stroke -> SELP.12
Stroke -> SELP.14
Stroke -> SELP.22
Stroke -> TGFBR3.10
Stroke -> TGFBR3.8
TGFBR3.10 -> TGFBR3.2
TGFBR3.10 -> TGFBR3.9
TGFBR3.2 -> TGFBR3.9
TGFBR3.7 -> CSF2.3
TGFBR3.7 -> TGFBR3.10
TGFBR3.8 -> TGFBR3.2
TGFBR3.8 -> TGFBR3.9
}"""

        original_dag = DagittyReader(string=sebastiani_model).read()

        dagitty_output = str(DagittyWriter(original_dag))
        reconstructed_dag = DagittyReader(string=dagitty_output).read()

        assert set(original_dag.edges()) == set(reconstructed_dag.edges())
        assert set(original_dag.nodes()) == set(reconstructed_dag.nodes())

        for parent, child in original_dag.edges():
            expected_edge_str = f"{parent} -> {child}"
            assert expected_edge_str in dagitty_output, f"Missing edge: {expected_edge_str}"
