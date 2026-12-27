import pytest
from sklearn.base import clone as sklearn_clone
from skbase.lookup import all_objects

from pgmpy.base import ADMG, DAG, MAG, PAG, PDAG, SimpleCausalModel
from pgmpy.base._base import _CoreGraph
from pgmpy.causal_discovery._base import BaseCausalDiscovery
from pgmpy.causal_discovery.bivariate_scores import BaseBivariateScore
from pgmpy.ci_tests import BaseCITest
from pgmpy.metrics._base import BaseSupervisedMetric, BaseUnsupervisedMetric
from pgmpy.models import DiscreteBayesianNetwork, DynamicBayesianNetwork, LinearGaussianBayesianNetwork
from pgmpy.readwrite._base import BaseReader, BaseWriter
from pgmpy.registry import OBJECT_TYPES, TAG_REGISTER, all_tags, check_tag_is_valid
from pgmpy.structure_score import BaseStructureScore

OBJECTS = [
    cls
    for base, package in [
        (BaseCausalDiscovery, "pgmpy.causal_discovery"),
        (BaseCITest, "pgmpy.ci_tests"),
        (BaseStructureScore, "pgmpy.structure_score"),
        (BaseBivariateScore, "pgmpy.causal_discovery"),
        (BaseSupervisedMetric, "pgmpy.metrics"),
        (BaseUnsupervisedMetric, "pgmpy.metrics"),
        (BaseReader, "pgmpy.readwrite"),
        (BaseWriter, "pgmpy.readwrite"),
    ]
    for cls in all_objects(object_types=base, package_name=package, return_names=False)
]


def test_tag_register_is_well_formed():
    for tag_name, object_type, tag_type, description in TAG_REGISTER:
        assert isinstance(tag_name, str) and isinstance(description, str) and description
        assert object_type in OBJECT_TYPES
        assert tag_type in ("bool", "str") or (tag_type[0] in ("str", "list") and isinstance(tag_type[1], list))

    pairs = [(tag[0], tag[1]) for tag in TAG_REGISTER]
    assert len(pairs) == len(set(pairs))


@pytest.mark.parametrize("cls", OBJECTS, ids=lambda cls: f"{cls.__module__}.{cls.__name__}")
def test_object_tags_are_registered_and_valid(cls):
    tags = cls.get_class_tags()
    assert tags.keys() == {tag[0] for tag in all_tags(tags["object_type"])}
    assert tags["name"] == tags["name"].lower()
    for tag_name, tag_value in tags.items():
        check_tag_is_valid(tag_name, tag_value)


@pytest.mark.parametrize("object_type", [object_type for object_type in OBJECT_TYPES if object_type != "graph"])
def test_object_names_are_unique(object_type):
    names = [cls.get_class_tag("name") for cls in OBJECTS if cls.get_class_tag("object_type") == object_type]
    assert names and len(names) == len(set(names))


@pytest.mark.parametrize("cls", [_CoreGraph, DAG, PDAG, PAG, MAG, ADMG])
def test_graph_tags_are_registered_and_valid(cls):
    tags = cls.get_class_tags()
    assert tags["object_type"] == "graph"
    assert tags.keys() == {tag[0] for tag in all_tags("graph")}
    expected_edge_types = sorted(cls.SUPPORTED_EDGE_TYPES) if hasattr(cls, "SUPPORTED_EDGE_TYPES") else ["->"]
    assert tags["supported_edge_types"] == expected_edge_types
    graph = cls()
    assert graph.get_tags() == tags
    for tag_name, tag_value in tags.items():
        check_tag_is_valid(tag_name, tag_value)


@pytest.mark.parametrize(
    "cls",
    [SimpleCausalModel, DynamicBayesianNetwork, DiscreteBayesianNetwork, LinearGaussianBayesianNetwork],
)
def test_dag_subclasses_inherit_graph_tags(cls):
    assert cls.get_class_tag("object_type") == "graph"
    assert cls.get_class_tag("supported_edge_types") == ["->"]
    assert cls.get_class_tag("supports_latents") is True
    assert cls.get_class_tag("supports_invisible_edges") is False
    assert cls.get_class_tag("supports_parallel_edges") is False


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (_CoreGraph, {"edge_list": [("A", "B", "->"), ("B", "C", "<>")], "latents": {"L"}}),
        (DAG, {"ebunch": [("A", "B"), ("B", "C")], "latents": {"L"}}),
        (PDAG, {"edge_list": [("A", "B", "->"), ("B", "C", "--")], "latents": {"L"}}),
        (PAG, {"edge_list": [("A", "B", "o>"), ("B", "C", "->")]}),
        (MAG, {"edge_list": [("A", "B", "->"), ("B", "C", "<>")]}),
        (ADMG, {"edge_list": [("A", "B", "->"), ("B", "C", "<>")]}),
        (SimpleCausalModel, {"exposures": "A", "outcomes": "C", "confounders": "U"}),
        (DynamicBayesianNetwork, {"ebunch": [(("A", 0), ("B", 0)), (("A", 0), ("A", 1))]}),
        (DiscreteBayesianNetwork, {"ebunch": [("A", "B"), ("B", "C")], "latents": {"L"}}),
        (LinearGaussianBayesianNetwork, {"ebunch": [("A", "B"), ("B", "C")], "latents": {"L"}}),
    ],
)
def test_graph_base_object_methods_preserve_graph(cls, kwargs):
    graph = cls(**kwargs)

    def snapshot(graph):
        nodes = set(graph.nodes())
        edges = frozenset(graph.get_edges(data=True)) if hasattr(graph, "get_edges") else frozenset(graph.edges())
        roles = {key: frozenset(value) for key, value in graph.get_role_dict().items()}
        return nodes, edges, roles

    original = snapshot(graph)
    assert graph.get_params() == {}

    cloned = graph.clone()
    assert cloned is not graph
    assert type(cloned) is type(graph)
    assert snapshot(cloned) == original

    cloned = sklearn_clone(graph)
    assert cloned is not graph
    assert type(cloned) is type(graph)
    assert snapshot(cloned) == original

    assert graph.reset() is graph
    assert snapshot(graph) == original
    assert graph.set_params() is graph
    assert snapshot(graph) == original
    with pytest.raises(ValueError, match="no settable parameters"):
        graph.set_params(unknown=True)
    assert snapshot(graph) == original


def test_check_tag_is_valid():
    check_tag_is_valid("assumption:linearity", False)
    check_tag_is_valid("default_for", None)
    check_tag_is_valid("supported_graph_types", [PAG])
    with pytest.raises(KeyError):
        check_tag_is_valid("not_a_tag", True)
    with pytest.raises(ValueError, match="must be a bool"):
        check_tag_is_valid("assumption:linearity", None)
    with pytest.raises(ValueError, match="must be one of"):
        check_tag_is_valid("identifiable_graph", "text")


def test_all_tags():
    assert {tag[1] for tag in all_tags()} == set(OBJECT_TYPES)
    assert {tag[1] for tag in all_tags(["ci_test", "structure_score"])} == {"ci_test", "structure_score"}
    assert {tag[1] for tag in all_tags("graph")} == {"graph"}
    df = all_tags("causal_discovery", as_dataframe=True)
    assert list(df.columns) == ["name", "object_type", "type", "description"]
    assert "capability:multivariate" in df["name"].values
