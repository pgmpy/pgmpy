import numpy as np
import pytest
from mock import MagicMock, patch

from pgmpy.example_models import load_model
from pgmpy.factors.discrete import DiscreteFactor, State, TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork, DiscreteMarkovNetwork
from pgmpy.sampling import GibbsSampling


@pytest.fixture
def bayesian_model():
    diff_cpd = TabularCPD("diff", 2, [[0.6], [0.4]])
    intel_cpd = TabularCPD("intel", 2, [[0.7], [0.3]])
    grade_cpd = TabularCPD(
        "grade",
        3,
        [[0.3, 0.05, 0.9, 0.5], [0.4, 0.25, 0.08, 0.3], [0.3, 0.7, 0.02, 0.2]],
        evidence=["diff", "intel"],
        evidence_card=[2, 2],
    )
    model = DiscreteBayesianNetwork()
    model.add_nodes_from(["diff", "intel", "grade"])
    model.add_edges_from([("diff", "grade"), ("intel", "grade")])
    model.add_cpds(diff_cpd, intel_cpd, grade_cpd)
    return model


@pytest.fixture
def bayesian_model_sprinkler():
    cpt_cloudy = TabularCPD("Cloudy", 2, [[0.5], [0.5]])
    cpt_sprinkler = TabularCPD(
        "Sprinkler",
        2,
        [[0.5, 0.9], [0.5, 0.1]],
        evidence=["Cloudy"],
        evidence_card=[2],
    )
    cpt_rain = TabularCPD(
        "Rain",
        2,
        [[0.8, 0.2], [0.2, 0.8]],
        evidence=["Cloudy"],
        evidence_card=[2],
    )
    cpt_wet_grass = TabularCPD(
        "Wet_Grass",
        2,
        [[1, 0.1, 0.1, 0.01], [0, 0.9, 0.9, 0.99]],
        evidence=["Sprinkler", "Rain"],
        evidence_card=[2, 2],
    )
    model = DiscreteBayesianNetwork()
    model.add_edges_from(
        [
            ("Cloudy", "Sprinkler"),
            ("Cloudy", "Rain"),
            ("Sprinkler", "Wet_Grass"),
            ("Rain", "Wet_Grass"),
        ]
    )
    model.add_cpds(cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass)
    return model


@pytest.fixture
def markov_model():
    model = DiscreteMarkovNetwork([("A", "B"), ("C", "B"), ("B", "D")])
    factor_ab = DiscreteFactor(["A", "B"], [2, 3], [1, 2, 3, 4, 5, 6])
    factor_cb = DiscreteFactor(["C", "B"], [4, 3], [3, 1, 4, 5, 7, 8, 1, 3, 10, 4, 5, 6])
    factor_bd = DiscreteFactor(["B", "D"], [3, 2], [5, 7, 2, 1, 9, 3])
    model.add_factors(factor_ab, factor_cb, factor_bd)
    return model


@pytest.fixture
def gibbs(bayesian_model):
    return GibbsSampling(bayesian_model)


@patch("pgmpy.sampling.GibbsSampling._get_kernel_from_markov_model", autospec=True)
def test_init_markov_model(get_kernel):
    model = MagicMock(spec_set=DiscreteMarkovNetwork)
    gibbs = GibbsSampling(model)
    get_kernel.assert_called_once_with(gibbs, model)


def test_get_kernel_from_bayesian_model(bayesian_model):
    gibbs = GibbsSampling()
    gibbs._get_kernel_from_bayesian_model(bayesian_model)
    assert list(gibbs.variables) == list(bayesian_model.nodes())
    assert gibbs.cardinalities == {"diff": 2, "intel": 2, "grade": 3}


def test_get_kernel_from_bayesian_model_sprinkler(bayesian_model_sprinkler):
    gibbs = GibbsSampling()
    gibbs._get_kernel_from_bayesian_model(bayesian_model_sprinkler)
    assert list(gibbs.variables) == list(bayesian_model_sprinkler.nodes())
    assert gibbs.cardinalities == {
        "Cloudy": 2,
        "Rain": 2,
        "Sprinkler": 2,
        "Wet_Grass": 2,
    }


def test_get_kernel_from_markov_model(markov_model):
    gibbs = GibbsSampling()
    gibbs._get_kernel_from_markov_model(markov_model)
    assert list(gibbs.variables) == list(markov_model.nodes())
    assert gibbs.cardinalities == {"A": 2, "B": 3, "C": 4, "D": 2}


def test_sample(gibbs):
    start_state = [State("diff", 0), State("intel", 0), State("grade", 0)]
    sample = gibbs.sample(start_state, 2)
    assert len(sample) == 2
    assert len(sample.columns) == 3
    assert "diff" in sample.columns
    assert "intel" in sample.columns
    assert "grade" in sample.columns
    assert set(sample["diff"]).issubset({0, 1})
    assert set(sample["intel"]).issubset({0, 1})
    assert set(sample["grade"]).issubset({0, 1, 2})


def test_sample_sprinkler(bayesian_model_sprinkler):
    gibbs = GibbsSampling(bayesian_model_sprinkler)
    nodes = set(bayesian_model_sprinkler.nodes)
    sample = gibbs.sample(size=2)
    assert len(sample) == 2
    assert len(sample.columns) == 4
    assert nodes == set(sample.columns)
    for node in nodes:
        assert set(sample[node]).issubset({0, 1})


def test_sample_limit(gibbs, bayesian_model):
    samples = gibbs.sample(size=int(1e4))
    marginal_prob = VariableElimination(bayesian_model).query(
        list(bayesian_model.nodes()), joint=False, show_progress=False
    )
    sample_prob = {node: samples.loc[:, node].value_counts() / 1e4 for node in bayesian_model.nodes()}
    for node in bayesian_model.nodes():
        assert np.allclose(
            sorted(marginal_prob[node].values),
            sorted(sample_prob[node].values),
            atol=0.05,
        )


@patch("pgmpy.sampling.GibbsSampling._random_state", autospec=True)
def test_sample_less_arg(random_state, gibbs):
    gibbs.state = None
    random_state.return_value = [
        State("diff", 0),
        State("intel", 0),
        State("grade", 0),
    ]
    sample = gibbs.sample(size=2)
    random_state.assert_called_once()
    assert random_state.call_args.args[0] is gibbs
    assert isinstance(random_state.call_args.args[1], np.random.Generator)
    assert len(sample) == 2


def test_generate_sample(gibbs):
    start_state = [State("diff", 0), State("intel", 0), State("grade", 0)]
    gen = gibbs.generate_sample(start_state, 2)
    samples = [sample for sample in gen]
    assert len(samples) == 2
    assert {
        samples[0][0].var,
        samples[0][1].var,
        samples[0][2].var,
    } == {"diff", "intel", "grade"}
    assert {
        samples[1][0].var,
        samples[1][1].var,
        samples[1][2].var,
    } == {"diff", "intel", "grade"}


@patch("pgmpy.sampling.GibbsSampling._random_state", autospec=True)
def test_generate_sample_less_arg(random_state, gibbs):
    gibbs.state = None
    gen = gibbs.generate_sample(size=2)
    samples = [sample for sample in gen]
    random_state.assert_called_once()
    assert random_state.call_args.args[0] is gibbs
    assert isinstance(random_state.call_args.args[1], np.random.Generator)
    assert len(samples) == 2


def test_seeded_start_state_is_reproducible():
    model = load_model("bnlearn/asia")
    assert np.array_equal(
        np.asarray(GibbsSampling(model).sample(size=3, rng=1)), np.asarray(GibbsSampling(model).sample(size=3, rng=1))
    )


def test_conditional_samples(gibbs, bayesian_model):
    evidence = {"grade": 0, "intel": 0}
    samples = gibbs.sample(size=5001, evidence=evidence, rng=42)
    for var, value in evidence.items():
        assert (samples[var] == value).all()

    posterior = VariableElimination(bayesian_model).query(["diff"], evidence=evidence, show_progress=False)
    # P(diff=1 | grade=0, intel=0) = 0.4 * 0.9 / (0.6 * 0.3 + 0.4 * 0.9).
    expected = posterior.values[1].item()
    assert expected == pytest.approx(2 / 3)
    assert samples["diff"].iloc[1:].mean() == pytest.approx(expected, abs=0.03)

    # The generator starts after the first sweep, whereas sample includes the initial state.
    generated = GibbsSampling(bayesian_model).generate_sample(size=10, evidence=evidence, rng=42)
    assert [dict(state) for state in generated] == samples.iloc[1:11].to_dict("records")


@pytest.mark.parametrize("model_type", [DiscreteBayesianNetwork, DiscreteMarkovNetwork])
def test_evidence_uses_state_indices(model_type):
    model = model_type([("A", "B")])
    names = {"A": [1, 0], "B": [1, 0]}
    if model_type is DiscreteBayesianNetwork:
        model.add_cpds(
            TabularCPD("A", 2, [[0.5], [0.5]], state_names={"A": names["A"]}),
            TabularCPD("B", 2, [[0.9, 0.1], [0.1, 0.9]], evidence=["A"], evidence_card=[2], state_names=names),
        )
    else:
        model.add_factors(DiscreteFactor(["A", "B"], [2, 2], [9, 1, 1, 9], state_names=names))
    samples = GibbsSampling(model).sample(size=2001, evidence={"B": 0}, rng=42)
    assert (samples["B"] == 0).all()
    assert samples["A"].iloc[1:].mean() == pytest.approx(0.1, abs=0.03)


def test_evidence_per_call(markov_model):
    gibbs = GibbsSampling(markov_model)
    start = [State("A", 0), State("B", 2), State("C", 3), State("D", 0)]
    assert gibbs.sample(start, size=3, evidence=dict(start), rng=42).to_dict("records") == [dict(start)] * 3
    assert gibbs.sample(size=1, evidence={"B": 0}, rng=42).iloc[0]["B"] == 0
    generated = gibbs.generate_sample(size=5, evidence={"B": 1}, rng=42)
    assert dict(next(generated))["B"] == 1
    gibbs.sample(size=2, evidence={"B": 2}, rng=42)
    assert [dict(state)["B"] for state in generated] == [1] * 4
    assert gibbs.sample(size=50, rng=42)["B"].nunique() > 1
    assert (
        GibbsSampling(markov_model)
        .sample(size=5, evidence={}, rng=42)
        .equals(GibbsSampling(markov_model).sample(size=5, rng=42))
    )


@pytest.mark.parametrize(
    ("evidence", "error"),
    [
        ({"unknown": 0}, ValueError),
        ({"grade": -1}, ValueError),
        ({"grade": 3}, ValueError),
        ({"grade": 1.5}, TypeError),
        ([("grade", 1)], TypeError),
    ],
)
def test_invalid_evidence(gibbs, evidence, error):
    with pytest.raises(error, match="^evidence"):
        gibbs.sample(evidence=evidence, rng=42)
    with pytest.raises(error, match="^evidence"):
        next(gibbs.generate_sample(evidence=evidence, rng=42))
    assert gibbs.state is None


def test_evidence_start_state(gibbs):
    start = [State("grade", 2), State("intel", 0), State("diff", 1)]
    with pytest.raises(ValueError, match="conflict"):
        gibbs.sample(start, evidence={"grade": 1}, rng=42)
    for invalid in ({"intel": -1}, {"intel": 2}, {"extra": 1}):
        with pytest.raises(ValueError, match="start_state"):
            gibbs.sample({**dict(start), **invalid}, evidence={"grade": 2}, rng=42)
    with pytest.raises(ValueError, match="start_state"):
        gibbs.sample({"grade": 2}, evidence={"grade": 2}, rng=42)
    with pytest.raises(TypeError, match="start_state"):
        gibbs.sample({**dict(start), "intel": 0.5}, evidence={"grade": 2}, rng=42)
    assert gibbs.state is None
    samples = gibbs.sample(start, size=5, evidence={"grade": 2}, rng=42)
    assert samples.iloc[0].to_dict() == dict(start)
    assert (samples["grade"] == 2).all()


def test_zero_probability_evidence(bayesian_model_sprinkler):
    gibbs = GibbsSampling(bayesian_model_sprinkler)
    for wet in (1, True, np.bool_(True)):
        with pytest.raises(ValueError, match="zero probability"):
            gibbs.sample(evidence={"Sprinkler": 0, "Rain": 0, "Wet_Grass": wet}, rng=42)
    assert gibbs.state is None
    start = {"Cloudy": 0, "Sprinkler": 0, "Rain": 0, "Wet_Grass": 1}
    with pytest.raises(ValueError, match="start_state has zero probability"):
        gibbs.sample(start, evidence={"Wet_Grass": 1}, rng=42)
    dry = {"Sprinkler": False, "Rain": False, "Wet_Grass": False}
    assert dict(next(gibbs.generate_sample(evidence=dry, rng=42)))["Wet_Grass"] == 0
    samples = gibbs.sample(size=10, evidence={"Wet_Grass": 1}, rng=42)
    assert (samples["Wet_Grass"] == 1).all()
    assert (samples["Sprinkler"] | samples["Rain"]).all()


@pytest.mark.parametrize(("parent", "child"), [("A", "B"), (0, 1)])
def test_latent_evidence(parent, child):
    model = DiscreteBayesianNetwork([(parent, child)], latents={parent})
    model.add_cpds(
        TabularCPD(parent, 2, [[0.5], [0.5]]),
        TabularCPD(child, 2, [[1, 0], [0, 1]], evidence=[parent], evidence_card=[2]),
    )
    gibbs = GibbsSampling(model)
    evidence = {parent: 1}
    assert gibbs.sample(evidence=evidence, rng=42).to_dict("records") == [{str(child): 1}]
    assert dict(next(gibbs.generate_sample(evidence=evidence, rng=42))) == {child: 1}
    assert dict(next(gibbs.generate_sample(evidence=evidence, include_latents=True, rng=42)))[parent] == 1


def test_rare_evidence():
    model = DiscreteBayesianNetwork([("A", "B"), ("A", "C")])
    model.add_cpds(TabularCPD("A", 2, [[0.5], [0.5]]))
    likelihoods = np.array([[1, 1], [1e-200, 2e-200]])
    for child in ("B", "C"):
        model.add_cpds(TabularCPD(child, 2, likelihoods, evidence=["A"], evidence_card=[2]))

    # Each observed child doubles the odds of A=1, even though the product underflows.
    samples = GibbsSampling(model).sample(size=2001, evidence={"B": 1, "C": 1}, rng=42)
    assert samples["A"].iloc[1:].mean() == pytest.approx(4 / 5, abs=0.03)
