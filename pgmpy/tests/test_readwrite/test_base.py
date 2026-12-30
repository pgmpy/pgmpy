import warnings

import pytest
from skbase.lookup import all_objects

from pgmpy.base import ADMG, DAG, MAG, PDAG, UndirectedGraph
from pgmpy.example_models import load_model
from pgmpy.models import SEM, DiscreteBayesianNetwork, DiscreteMarkovNetwork, LinearGaussianBayesianNetwork
from pgmpy.readwrite._base import BaseReader, BaseWriter

READERS = {
    reader.get_class_tag("name"): reader
    for reader in all_objects(object_types=BaseReader, package_name="pgmpy.readwrite", return_names=False)
}
WRITERS = {
    writer.get_class_tag("name"): writer
    for writer in all_objects(object_types=BaseWriter, package_name="pgmpy.readwrite", return_names=False)
}


@pytest.fixture(scope="module")
def models():
    return {"discrete": load_model("bnlearn/asia"), "json": load_model("bnlearn/ecoli70")}


@pytest.mark.parametrize("name", READERS)
def test_reader_writer(models, name):
    with pytest.raises(ValueError, match="exactly one"):
        READERS[name]()
    with pytest.raises(ValueError, match="exactly one"):
        READERS[name](path="model", string="model")
    with pytest.raises(TypeError, match=WRITERS[name].__name__):
        WRITERS[name](UndirectedGraph([("A", "B")]))

    writer = WRITERS[name](models.get(name, models["discrete"]))
    text = str(writer)
    assert str(writer) == text
    reader = READERS[name](string=text)
    assert len(reader.read().edges()) == len(writer.model.edges())
    assert len(reader.get_model().edges()) == len(writer.model.edges())


def test_save_load(models, tmp_path):
    dag = DAG([("A", "B"), ("C", "B")], latents={"C"}, exposures={"A"}, outcomes={"B"})
    dag.add_node("carry matches")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dag.save(tmp_path / "graph.txt")
    loaded = DAG.load(tmp_path / "graph.txt")
    assert set(loaded.nodes()) == set(dag.nodes())
    assert set(loaded.edges()) == set(dag.edges())
    assert loaded.get_role_dict() == dag.get_role_dict()

    with pytest.warns(
        UserWarning,
        match="The dagitty format stores only the graph structure, so the CPDs of the DiscreteBayesianNetwork",
    ):
        models["discrete"].save(tmp_path / "asia.dagitty")
    with pytest.raises(
        TypeError,
        match="Expected the file to contain a DiscreteBayesianNetwork. Got a DAG. Read it with `DAG.load` instead.",
    ):
        DiscreteBayesianNetwork.load(tmp_path / "asia.dagitty")

    (tmp_path / "lgbn.txt").write_text("dag { X -> Y [beta=0.4] }")
    assert LinearGaussianBayesianNetwork.load(tmp_path / "lgbn.txt", filetype="dagitty").get_cpds("Y").beta[1] == 0.4

    sem_str = "dem60 =~ y1 + y2\nind60 =~ x1 + x2\ndem60 ~ ind60\ny1 ~~ y2"
    (tmp_path / "sem.txt").write_text(sem_str)
    sem = SEM.load(tmp_path / "sem.txt")
    assert type(sem) is SEM
    sem.save(tmp_path / "sem_saved.txt")
    assert (tmp_path / "sem_saved.txt").read_text() == sem_str

    latent_dag = DAG([("g", "f_1"), ("f_1", "x.1"), ("f_1", "x.2"), ("x.1", "x.2")], latents={"g", "f_1"})
    latent_dag.save(tmp_path / "dag.lavaan")
    assert (tmp_path / "dag.lavaan").read_text() == "f_1 =~ x.1 + x.2\ng =~ f_1\nx.2 ~ x.1"
    loaded = DAG.load(tmp_path / "dag.lavaan")
    assert set(loaded.edges()) == set(latent_dag.edges())
    assert loaded.latents == {"g", "f_1"}

    type("SubDAG", (DAG,), {})([("A", "B")]).save(tmp_path / "subdag.txt")
    assert (tmp_path / "subdag.txt").read_text() == "dag {\nA -> B\n}"

    for graph_class in (PDAG, MAG, ADMG, UndirectedGraph, DiscreteMarkovNetwork):
        assert not hasattr(graph_class, "save")
