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
def test_reader_writer_input_validation(name):
    reader, writer = READERS[name], WRITERS[name]
    with pytest.raises(ValueError, match="exactly one"):
        reader()
    with pytest.raises(ValueError, match="exactly one"):
        reader(path="model", string="model")
    with pytest.raises(TypeError, match=writer.__name__):
        writer(UndirectedGraph([("A", "B")]))


@pytest.mark.parametrize("name", WRITERS)
def test_writer_str_is_repeatable_string(models, name):
    writer = WRITERS[name](models.get(name, models["discrete"]))
    text = str(writer)
    assert isinstance(text, str)
    assert str(writer) == text


@pytest.mark.parametrize("name", READERS)
def test_get_model_deprecated_alias(models, name):
    reader_class, writer_class = READERS[name], WRITERS[name]
    reader = reader_class(string=str(writer_class(models.get(name, models["discrete"]))))
    with pytest.warns(FutureWarning, match=rf"{reader_class.__name__}\.read"):
        assert set(reader.get_model().edges()) == set(reader.read().edges())


def test_graph_save_load(models, tmp_path):
    dag = DAG([("A", "B"), ("C", "B")], latents={"C"}, exposures={"A"}, outcomes={"B"})
    dag.add_node("carry matches")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dag.save(tmp_path / "graph.txt")
    loaded = DAG.load(tmp_path / "graph.txt")
    assert set(loaded.edges()) == set(dag.edges())
    assert set(loaded.nodes()) == set(dag.nodes())
    assert loaded.latents == {"C"}
    assert loaded.get_role("exposures") == ["A"]
    assert loaded.get_role("outcomes") == ["B"]

    asia = models["discrete"]
    for filetype in ("dagitty", "lavaan"):
        with pytest.warns(
            UserWarning,
            match=f"The {filetype} format stores only the graph structure, so the CPDs of the DiscreteBayesianNetwork "
            f'are not saved. Read the file with `DAG.load\\(filename, filetype="{filetype}"\\)`.',
        ):
            asia.save(tmp_path / f"asia_{filetype}.txt", filetype=filetype)
        assert set(DAG.load(tmp_path / f"asia_{filetype}.txt", filetype=filetype).edges()) == set(asia.edges())
        with pytest.raises(
            TypeError,
            match="Expected the file to contain a DiscreteBayesianNetwork. Got a DAG. Read it with `DAG.load` instead.",
        ):
            DiscreteBayesianNetwork.load(tmp_path / f"asia_{filetype}.txt", filetype=filetype)
    (tmp_path / "lgbn.txt").write_text("dag { X -> Y [beta=0.4] }")
    lgbn = LinearGaussianBayesianNetwork.load(tmp_path / "lgbn.txt", filetype="dagitty")
    assert lgbn.get_cpds("Y").beta[1] == 0.4
    type("SubDAG", (DAG,), {})([("A", "B")]).save(tmp_path / "subdag.txt")
    assert (tmp_path / "subdag.txt").read_text() == "dag {\nA -> B\n}"

    sem_str = "dem60 =~ y1 + y2\nind60 =~ x1 + x2\ndem60 ~ ind60\ny1 ~~ y2"
    (tmp_path / "sem.txt").write_text(sem_str)
    sem = SEM.load(tmp_path / "sem.txt")
    assert type(sem) is SEM
    assert sem.latents == {"dem60", "ind60"}
    sem.save(tmp_path / "sem_saved.txt")
    assert (tmp_path / "sem_saved.txt").read_text() == sem_str

    latent_dag = DAG([("g", "f_1"), ("f_1", "x.1"), ("f_1", "x.2"), ("x.1", "x.2")], latents={"g", "f_1"})
    latent_dag.save(tmp_path / "dag.lavaan")
    assert (tmp_path / "dag.lavaan").read_text() == "f_1 =~ x.1 + x.2\ng =~ f_1\nx.2 ~ x.1"
    loaded = DAG.load(tmp_path / "dag.lavaan")
    assert set(loaded.edges()) == set(latent_dag.edges())
    assert loaded.latents == {"g", "f_1"}
    with pytest.raises(TypeError, match="Expected the file to contain a DiscreteBayesianNetwork. Got a DAG."):
        DiscreteBayesianNetwork.load(tmp_path / "dag.lavaan")

    markov = asia.to_markov_model()
    markov.save(tmp_path / "asia.uai")
    loaded = DiscreteMarkovNetwork.load(tmp_path / "asia.uai")
    assert len(loaded.nodes()) == len(markov.nodes())
    assert len(loaded.factors) == len(markov.factors)

    for graph_class in (PDAG, MAG, ADMG, UndirectedGraph):
        assert not hasattr(graph_class, "save")
