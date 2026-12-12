import networkx as nx
import numpy as np
import pandas as pd
import pytest

from pgmpy.base import DAG
from pgmpy.example_models import load_model
from pgmpy.metrics import FisherC

SEED = 42
N_SAMPLES = 1_000
EDGE_PROB = 0.1  # probability of an edge in the lower triangle


def _random_dag_with_same_nodes(model, rng, edge_prob: float = EDGE_PROB) -> DAG:
    """Generate a random DAG over the same node set as `model`."""
    nodes = list(model.nodes())
    n = len(nodes)

    adj = np.tril(rng.choice([0, 1], p=[1 - edge_prob, edge_prob], size=(n, n)), k=-1)
    g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    nx.relabel_nodes(g, {i: nodes[i] for i in range(n)}, copy=False)

    return DAG(g.edges())


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture
def models_and_data(rng):
    out = {}
    for name in ("cancer", "alarm"):
        model = load_model(f"bnlearn/{name}")
        out[name] = {
            "true": model,
            "random": _random_dag_with_same_nodes(model, rng),
            "data": model.simulate(N_SAMPLES, rng=SEED),
        }
    return out


@pytest.mark.parametrize(
    ("model_name", "graph_key", "ndigits", "expected"),
    [
        ("cancer", "true", 4, 0.6177),
        ("cancer", "random", 4, 0.9999),
        ("alarm", "true", 4, 0.2708),
        ("alarm", "random", 4, 0.0),
    ],
)
def test_fisherc(models_and_data, model_name, graph_key, ndigits, expected):
    bundle = models_and_data[model_name]
    p_value = FisherC(ci_test="chi_square").evaluate(X=bundle["data"], causal_graph=bundle[graph_key])
    assert round(p_value, ndigits) == expected


@pytest.mark.parametrize(
    ("model_name", "graph_key", "ndigits", "expected_pval", "expected_rmsea"),
    [
        ("cancer", "true", 4, 0.6177, 0),
        ("cancer", "random", 4, 0.9999, 0),
        ("alarm", "true", 4, 0.2708, 0.0049),
        ("alarm", "random", 4, 0.0, 0.0484),
    ],
)
def test_rmsea(models_and_data, model_name, graph_key, ndigits, expected_pval, expected_rmsea):
    bundle = models_and_data[model_name]
    p_value, rmsea = FisherC(ci_test="chi_square", compute_rmsea=True).evaluate(
        X=bundle["data"], causal_graph=bundle[graph_key]
    )
    assert round(p_value, ndigits) == expected_pval
    assert round(rmsea, ndigits) == expected_rmsea

def test_fisherc_keeps_small_pvalue():
    rng = np.random.default_rng(0)
    n_samples = 2000
    latent = (rng.random(n_samples) < 0.5).astype(int)
    data = pd.DataFrame(
        {
            f"X{i}": np.where(rng.random(n_samples) < 0.9, latent, 1 - latent)
            for i in range(10)
        }
    )
    causal_graph = DAG()
    causal_graph.add_nodes_from(data.columns)

    p_value = FisherC(ci_test="chi_square").evaluate(X=data, causal_graph=causal_graph)

    assert p_value > 0
    assert p_value < 1e-100
