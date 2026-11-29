import pytest

from pgmpy.base.ADMG import ADMG
from pgmpy.base.DAG import DAG


class TestADMGInitialization:
    """Test ADMG initialization and basic setup."""

    def test_empty_initialization(self):
        """Test creating an empty ADMG."""
        admg = ADMG()
        assert len(admg.nodes) == 0
        assert len(admg.edges) == 0
        assert len(admg.latents) == 0
        assert len(admg.get_roles()) == 0

    def test_initialization_with_directed_edges(self):
        """Test initialization with directed edges."""
        directed_edges = [("A", "B", "->"), ("B", "C", "->")]
        admg = ADMG(edge_list=directed_edges)

        assert "A" in admg.nodes
        assert "B" in admg.nodes
        assert "C" in admg.nodes
        assert admg.has_edge("A", "B")
        assert admg.has_edge("B", "C")

    def test_initialization_with_bidirected_edges(self):
        """Test initialization with bidirected edges."""
        bidirected_edges = [("X", "Y", "<>"), ("Y", "Z", "<>")]
        admg = ADMG(edge_list=bidirected_edges)

        assert "X" in admg.nodes
        assert "Y" in admg.nodes
        assert "Z" in admg.nodes
        # Bidirected edges create edges in both directions
        assert admg.has_edge("X", "Y")
        assert admg.has_edge("Y", "X")

    def test_initialization_with_roles(self):
        """Test initialization with roles variables."""
        directed_edges = [("A", "C", "->"), ("B", "C", "->")]
        roles = {"exposures": ("A", "B"), "outcomes": ["C"]}
        admg = ADMG(edge_list=directed_edges, roles=roles)

        assert set(admg.get_role("exposures")) == {"A", "B"}
        assert admg.get_role("outcomes") == ["C"]
        assert set(admg.get_roles()) == {"exposures", "outcomes"}
        assert admg.get_role_dict() == {"exposures": ["A", "B"], "outcomes": ["C"]}

    def test_latents_rejected(self):
        """Every vertex of an ADMG is observed; latent confounding is expressed only through `<>` edges."""
        edges = [("X", "Y", "->"), ("L", "X", "->")]
        with pytest.raises(ValueError, match="Latent variables are not supported for ADMG"):
            ADMG(edge_list=edges, latents={"L"})
        with pytest.raises(ValueError, match="Latent variables are not supported for ADMG"):
            ADMG(edge_list=edges, roles={"latents": "L"})

        admg = ADMG(edge_list=edges, exposures={"X"}, latents=set())
        with pytest.raises(ValueError, match="Latent variables are not supported for ADMG"):
            admg.latents = {"L"}
        with pytest.raises(ValueError, match="Latent variables are not supported for ADMG"):
            admg.with_role(role="latents", variables="L")
        with pytest.raises(ValueError, match="Latent variables are not supported for ADMG"):
            admg.with_role(role="latents", variables="X", inplace=True)
        assert admg.get_role_dict() == {"exposures": ["X"]}


class TestADMGConversion:
    """Test conversion of an ADMG to its canonical DAG."""

    def test_to_dag(self):
        """Each `<>` edge becomes a new latent parent of its two endpoints; roles are kept."""
        admg = ADMG(edge_list=[("X", "M", "->"), ("M", "Y", "->"), ("Y", "X", "<>")], exposures={"X"}, outcomes={"Y"})
        dag = admg.to_dag()
        assert isinstance(dag, DAG)
        assert set(dag.nodes()) == {"X", "M", "Y", "U_X_Y"}
        assert set(dag.edges()) == {("X", "M"), ("M", "Y"), ("U_X_Y", "X"), ("U_X_Y", "Y")}
        assert dag.latents == {"U_X_Y"}
        assert dag.exposures == {"X"}
        assert dag.outcomes == {"Y"}

        assert admg.to_dag(latent_prefix="L").latents == {"L_X_Y"}

        # Projecting the canonical DAG recovers the ADMG, including a pair joined by both `->` and `<>`.
        admg = ADMG(
            edge_list=[("A", "B", "->"), ("A", "B", "<>"), ("B", "C", "<>"), ("A", "C", "<>"), ("C", "D", "->")],
            roles={"exposures": "A", "outcomes": "D"},
        )
        admg.add_node("E")
        assert admg.to_dag().to_admg() == admg

    def test_to_dag_name_collision(self):
        admg = ADMG(edge_list=[("X", "Y", "<>"), ("U_X_Y", "X", "->")])
        with pytest.raises(ValueError, match="U_X_Y"):
            admg.to_dag()
        assert admg.to_dag(latent_prefix="L").latents == {"L_X_Y"}


class TestADMGNodeOperations:
    """Test node addition and validation."""

    def test_add_node(self):
        """Test adding a single node."""
        admg = ADMG()
        admg.add_node("A")
        admg.add_node("B")

        assert set(admg.nodes()) == {"A", "B"}

    def test_add_nodes_from(self):
        """Test adding multiple nodes at once."""
        admg = ADMG()
        admg.add_nodes_from(["A", "B"])
        admg.add_nodes_from({"C", "D"})

        assert set(admg.nodes()) == {"A", "B", "C", "D"}


class TestADMGEdgeOperations:
    """Test edge addition and validation."""

    def test_add_directed_edge(self):
        """Test adding directed edges."""
        admg = ADMG()
        egdes = [("A", "B", "->"), ("B", "C", "->")]
        admg.add_edges_from(egdes)

        assert admg.has_edge("A", "B")
        assert set(admg.get_edges(data=True)) == {("A", "B", "->"), ("B", "C", "->")}

    def test_add_bidirected_edge(self):
        """Test adding bidirected edges."""
        admg = ADMG()
        admg.add_edge("X", "Y", "<>")

        assert admg.has_edge("X", "Y")
        assert set(admg.get_edges(data=True)) == {("X", "Y", "<>")}

    def test_add_directed_edges(self):
        """Test adding multiple directed edges at once."""
        admg = ADMG()
        edges = [("A", "B", "->"), ("B", "C", "->"), ("C", "D", "->")]
        admg.add_edges_from(edges)

        for u, v, _ in edges:
            assert admg.has_edge(u, v)

        assert set(admg.get_edges(data=True)) == set(edges)

    def test_add_bidirected_edgess_batch(self):
        """Test adding multiple bidirected edges at once."""
        admg = ADMG()
        edges = [("X", "Y", "<>"), ("Y", "Z", "<>")]
        admg.add_edges_from(edges)

        for u, v, _ in edges:
            assert admg.has_edge(u, v)

        assert set(admg.get_edges(data=True)) == set(edges)

    def test_cycle_detection(self):
        """Test that cycles are prevented in directed edges."""
        admg = ADMG()
        admg.add_edge("A", "B", "->")
        admg.add_edge("B", "C", "->")

        # This should raise an error as it creates a cycle
        with pytest.raises(ValueError):
            admg.add_edge("C", "A", "->")

    def test_cycle_several_edges(self):
        """Test that cycles are prevented in directed edges."""
        admg = ADMG()
        admg.add_edge("A", "B", "->")
        admg.add_edge("B", "C", "<>")
        admg.add_edge("C", "A", "->")

        assert admg.has_edge("C", "A") is True
        assert admg.has_path("A", "C", edge_types="->") is False

    def test_cycle_multi_edges(self):
        """Test that cycles are prevented in directed edges."""
        admg = ADMG()
        admg.add_edge("A", "B", "->")
        admg.add_edge("A", "C", "<>")
        admg.add_edge("B", "D", "->")
        admg.add_edge("C", "D", "<-")

        assert admg.has_path("A", "D", edge_types="->")

    def test_none_node_rejection(self):
        """Test that None nodes are rejected."""
        admg = ADMG()

        with pytest.raises(ValueError):
            admg.add_edge(None, "B", "->")

        with pytest.raises(ValueError):
            admg.add_edge("A", None, "<>")

    def test_self_bidirected_edge_rejection(self):
        """Test that self-loops in bidirected edges are rejected."""
        admg = ADMG()

        with pytest.raises(ValueError):
            admg.add_edge("A", "A", "<>")


class TestADMGRelationships:
    """Test getting parents, children, spouses, etc."""

    def setup_method(self):
        """Set up a test graph for relationship tests."""
        self.admg = ADMG()
        edges = [  # Directed, Bidirected
            ("A", "B", "->"),
            ("B", "C", "->"),
            ("D", "B", "->"),
            ("A", "D", "<>"),
            ("B", "E", "<>"),
        ]

        self.admg.add_edges_from(edges)

    def test_get_parents(self):
        """Test get_parents of nodes."""
        parents = self.admg.get_parents("B")

        assert "A" in parents
        assert "D" in parents
        assert len(parents) == 2

    def test_get_children(self):
        """Test getting children of nodes."""
        children = self.admg.get_children("B")

        assert "C" in children
        assert len(children) == 1

    def test_get_spouses(self):
        """Test getting spouses (bidirected connections)."""
        spouses_a = self.admg.get_spouses("A")
        spouses_b = self.admg.get_spouses("B")

        assert "D" in spouses_a
        assert "E" in spouses_b

    def test_get_ancestors(self):
        """Test getting ancestors."""
        ancestors_c = self.admg.get_ancestors("C")

        assert "A" in ancestors_c
        assert "B" in ancestors_c
        assert "D" in ancestors_c
        assert "C" in ancestors_c  # Node includes itself

    def test_get_descendants(self):
        """Test getting descendants."""
        descendants_a = self.admg.get_descendants("A")

        assert "B" in descendants_a
        assert "C" in descendants_a
        assert "A" in descendants_a  # Node includes itself

    def test_get_district(self):
        """Test getting district (bidirected connected components)."""
        # Graph: A->B, B->C, D->E, A<>D, B<>E
        # C-components: {A, D}, {B, E}, {C}
        # single node returns the c-component containing it
        district_a = self.admg.get_district("A")
        assert "A" in district_a
        assert "D" in district_a

        # nodes=None returns all c-components
        all_districts = self.admg.get_district()
        assert len(all_districts) == 3
        assert frozenset({"A", "D"}) in all_districts
        assert frozenset({"B", "E"}) in all_districts
        assert frozenset({"C"}) in all_districts

        # nodes as list returns c-components containing those nodes
        districts = self.admg.get_district(nodes=["A", "C"])
        assert len(districts) == 2
        assert frozenset({"A", "D"}) in districts
        assert frozenset({"C"}) in districts

        # DAG (no bidirected edges) - each node is its own district
        dag = ADMG(edge_list=[("X", "Y", "->"), ("Y", "Z", "->")])
        assert dag.get_district() == {frozenset({"X"}), frozenset({"Y"}), frozenset({"Z"})}

    def test_nonexistent_node_error(self):
        """Test that operations on nonexistent nodes raise errors."""
        with pytest.raises(ValueError):
            self.admg.get_parents("Z")

        with pytest.raises(ValueError):
            self.admg.get_children("Z")


class TestADMGGraphOperations:
    """Test advanced graph operations."""

    def setup_method(self):
        """Set up a test graph."""
        edges = [
            ("A", "B", "->"),
            ("B", "C", "->"),
            ("D", "E", "->"),
            ("A", "D", "<>"),
            ("B", "E", "<>"),
        ]
        self.admg = ADMG()

        self.admg.add_edges_from(edges)
        self.admg.add_node("F", latent=True)
        self.admg.with_role(role="exposures", variables={"A"}, inplace=True)
        self.admg.with_role(role="outcomes", variables={"C"}, inplace=True)

    def test_admg_equality(self):
        """
        Test the `__eq__` method
        which compares both graph structure and variable-role mappings to allow comparison of two models.
        """
        admg = ADMG(
            edge_list=[
                ("A", "B", "->"),
                ("B", "C", "->"),
                ("D", "E", "->"),
                ("A", "D", "<>"),
                ("B", "E", "<>"),
            ],
            roles={"exposures": ["A"], "outcomes": ["C"]},
        )

        # Case1: When the models are the same
        other1 = ADMG(
            edge_list=[
                ("A", "B", "->"),
                ("B", "C", "->"),
                ("D", "E", "->"),
                ("A", "D", "<>"),
                ("B", "E", "<>"),
            ],
            roles={"exposures": ["A"], "outcomes": ["C"]},
        )

        # Case2: When the models differ (DAG)
        other2 = DAG(
            ebunch=[("A", "C", "->"), ("D", "C", "->")],
            latents=["D"],
            roles={"exposures": "A", "adjustment": "D", "outcomes": "C"},
        )

        # Case3: When the directed edges differ
        other3 = ADMG(
            edge_list=[
                ("A", "C", "->"),
                ("B", "C", "->"),
                ("D", "E", "->"),
                ("A", "D", "<>"),
                ("B", "E", "<>"),
            ],
            roles={"exposures": ["A"], "outcomes": ["C"]},
        )

        # Case4: When the bidirected edges differ
        other4 = ADMG(
            edge_list=[
                ("A", "B", "->"),
                ("B", "C", "->"),
                ("D", "E", "->"),
                ("A", "E", "<>"),
                ("B", "E", "<>"),
            ],
            roles={"exposures": ["A"], "outcomes": ["C"]},
        )

        # Case5: When the roles variables differ
        other5 = ADMG(
            edge_list=[
                ("A", "B", "->"),
                ("B", "C", "->"),
                ("D", "E", "->"),
                ("A", "D", "<>"),
                ("B", "E", "<>"),
            ],
            roles={"exposures": ["A"], "adjustment": "D", "outcomes": ["C"]},
        )

        assert admg.__eq__(other1) is True
        assert admg.__eq__(other2) is False
        assert admg.__eq__(other3) is False
        assert admg.__eq__(other4) is False
        assert admg.__eq__(other5) is False

    def test_dagitty_roundtrip(self, tmp_path):
        admg = ADMG(
            edge_list=[("X", "Y", "->"), ("Z", "Y", "->"), ("X", "Z", "<>")],
            exposures={"X"},
            outcomes={"Y"},
        )
        admg.add_node("W")
        dagitty_str = admg.to_dagitty()
        assert dagitty_str == "dag {\nX -> Y\nX <-> Z\nZ -> Y\nW\nX [exposure]\nY [outcome]\n}"

        reconstructed = ADMG.from_dagitty(string=dagitty_str)
        assert reconstructed == admg

        dagitty_file = tmp_path / "model.dagitty"
        dagitty_file.write_text(dagitty_str, encoding="utf-8")
        from_file = ADMG.from_dagitty(filename=str(dagitty_file))
        assert from_file == admg

        with pytest.raises(ValueError):
            ADMG.from_dagitty()


    def test_dagitty_edge_cases(self):
        # 1. Isolated role-bearing node
        isolated = ADMG.from_dagitty("dag { X [exposure] }")
        assert set(isolated.nodes()) == {"X"}
        assert isolated.exposures == {"X"}

        # 2. Node names with spaces and quotes round-trip
        spaced = ADMG(
            edge_list=[("blood pressure", "heart rate", "->"), ("blood pressure", "risk factor", "<>")],
            exposures={"blood pressure"},
            outcomes={"heart rate"},
        )
        spaced.add_node("isolated node")
        exported = spaced.to_dagitty()
        assert '"blood pressure" -> "heart rate"' in exported
        assert '"blood pressure" <-> "risk factor"' in exported
        assert '"isolated node"' in exported
        assert '"blood pressure" [exposure]' in exported
        reloaded = ADMG.from_dagitty(exported)
        assert set(reloaded.nodes()) == {"blood pressure", "heart rate", "risk factor", "isolated node"}
        assert set(reloaded.get_edges(data=True)) == set(spaced.get_edges(data=True))
        assert reloaded.exposures == {"blood pressure"}
        assert reloaded.outcomes == {"heart rate"}

        # 3. Unsupported role raises ValueError
        custom = ADMG([("X", "Y", "->")], roles={"eligible": ["X"]})
        with pytest.raises(ValueError, match="Unsupported role"):
            custom.to_dagitty()
