import numpy as np
import pandas as pd
import pytest

from pgmpy.base import CausalInfluenceDiagram
from pgmpy.parameterization._base import BaseParameter


class FixedParameter(BaseParameter):
    """Small fitted parameterization used to test CID's BaseParameter integration."""

    _tags = {"variable_type": "discrete", "parent_type": "discrete"}

    def __init__(self, variable, evidence, states, probabilities):
        self.variable = variable
        self.evidence = evidence
        self.states = states
        self.probabilities = probabilities
        super().__init__()
        self.variable_ = variable
        self.evidence_ = sorted(evidence)
        self.variable_type_ = "discrete"
        self._is_fitted = True

    def _fit(self, X, y, sample_weight):
        raise NotImplementedError

    def _predict_proba(self, X):
        raise NotImplementedError

    def _sample(self, X, n_samples, *, rng):
        if X is None:
            index = pd.RangeIndex(n_samples)
            parent_values = [()] * n_samples
        else:
            index = X.index
            parent_values = X.itertuples(index=False, name=None)

        values = [
            rng.choice(self.states, p=self.probabilities[tuple(parent_assignment)])
            for parent_assignment in parent_values
        ]
        return pd.DataFrame({self.variable_: values}, index=index)


def parameter(variable, states, probabilities, evidence=None):
    return FixedParameter(variable, [] if evidence is None else evidence, states, probabilities)


def test_init_roles():
    cid = CausalInfluenceDiagram(
        ebunch=[("Treatment", "Health"), ("Treatment", "Utility"), ("Health", "Utility"), ("Latent", "Health")],
        decision_nodes=["Treatment"],
        utility_nodes=["Utility"],
        latents=["Latent"],
    )

    assert cid.chance_nodes == ["Health", "Latent"]
    assert cid.decision_nodes == ["Treatment"]
    assert cid.utility_nodes == ["Utility"]
    assert cid.latents == {"Latent"}
    assert cid.get_role("decision") == ["Treatment"]


def test_init_validation():
    with pytest.raises(ValueError, match="more than one role"):
        CausalInfluenceDiagram(decision_nodes=["A"], utility_nodes=["A"])

    with pytest.raises(ValueError, match="Cycles are not allowed"):
        CausalInfluenceDiagram([("A", "B"), ("B", "B")])


def test_add_node():
    cid = CausalInfluenceDiagram()

    cid.add_node("Age")
    cid.add_node("Risk", role="chance")
    assert cid.chance_nodes == ["Age", "Risk"]

    with pytest.warns(UserWarning, match="Overwriting role of node 'Risk'"):
        cid.add_node("Risk", role="chance")

    with pytest.warns(UserWarning, match="Overwriting role of node 'Age'"):
        cid.add_node("Age", role="decision")
    assert cid.chance_nodes == ["Risk"]
    assert cid.decision_nodes == ["Age"]

    with pytest.raises(ValueError, match="role must be one of"):
        cid.add_node("Invalid", role="observation")


def test_with_role():
    cid = CausalInfluenceDiagram([("X", "Y")])
    cid.with_role(role="utility", variables="X", inplace=True)

    assert cid.chance_nodes == ["Y"]
    assert cid.utility_nodes == ["X"]


def test_add_nodes_from():
    cid = CausalInfluenceDiagram()
    cid.add_nodes_from(["X", ("Decision", {"role": "decision"})])

    assert cid.chance_nodes == ["X"]
    assert cid.decision_nodes == ["Decision"]


def test_add_edge():
    cid = CausalInfluenceDiagram()
    cid.add_edge("A", "B")

    assert list(cid.edges()) == [("A", "B")]
    assert cid.chance_nodes == ["A", "B"]
    assert cid.decision_nodes == []
    assert cid.utility_nodes == []


def test_remove_nodes_from():
    cid = CausalInfluenceDiagram()
    cid.add_node("X")
    cid.add_node("Decision", role="decision")
    cid.set_probabilities("X", parameter("X", [0, 1], {(): [0.5, 0.5]}))

    cid.remove_nodes_from(["Decision", "X"])
    cid.add_node("X")

    with pytest.raises(ValueError, match="No probability parameterization assigned"):
        cid.check_model()


def test_set_probabilities():
    cid = CausalInfluenceDiagram([("X", "Y"), ("Y", "Utility")], utility_nodes=["Utility"])
    root = parameter("X", ["no", "yes"], {(): [0.5, 0.5]})
    child = parameter("Y", ["no", "yes"], {("no",): [0.5, 0.5], ("yes",): [0.5, 0.5]}, ["X"])
    wrong_parents = parameter("Y", ["no", "yes"], {(): [0.5, 0.5]})

    with pytest.raises(ValueError, match="Chance node 'X' is not in the graph"):
        CausalInfluenceDiagram().set_probabilities("X", root)
    with pytest.raises(ValueError, match=r"expected 'chance'\."):
        cid.set_probabilities("Utility", root)
    with pytest.raises(TypeError, match="Expected pgmpy BaseParameter"):
        cid.set_probabilities("X", object())
    with pytest.raises(ValueError, match="targets node 'Y'"):
        cid.set_probabilities("X", child)
    with pytest.raises(ValueError, match="evidence .* does not match the parents of node 'Y'"):
        cid.set_probabilities("Y", wrong_parents)

    cid.set_probabilities("X", root)
    cid.set_probabilities("Y", child)


def test_set_policy():
    cid = CausalInfluenceDiagram([("X", "Decision")], decision_nodes=["Decision"])
    root = parameter("X", [0, 1], {(): [0.5, 0.5]})
    policy = parameter("Decision", [0, 1], {(0,): [0.5, 0.5], (1,): [0.5, 0.5]}, ["X"])

    with pytest.raises(ValueError, match="Decision node 'X' is not in the graph"):
        CausalInfluenceDiagram().set_policy("X", root)
    with pytest.raises(ValueError, match=r"expected 'decision'\."):
        cid.set_policy("X", root)
    with pytest.raises(TypeError, match="Expected pgmpy BaseParameter"):
        cid.set_policy("Decision", object())

    cid.set_policy("Decision", policy)


def test_set_utility():
    cid = CausalInfluenceDiagram([("X", "Utility")], utility_nodes=["Utility"])
    utility = lambda values: np.zeros(len(values))

    with pytest.raises(ValueError, match="Utility node 'X' is not in the graph"):
        CausalInfluenceDiagram().set_utility("X", utility)
    with pytest.raises(ValueError, match=r"expected 'utility'\."):
        cid.set_utility("X", utility)

    cid.set_utility("Utility", utility)


def test_check_model():
    cid = CausalInfluenceDiagram([("X", "Utility")], utility_nodes=["Utility"])
    cid.set_probabilities("X", parameter("X", [0, 1], {(): [0.5, 0.5]}))

    with pytest.raises(ValueError, match="No utility function assigned"):
        cid.check_model()

    cid.set_utility("Utility", lambda values: np.zeros(len(values)))
    assert cid.check_model() is True

    cid.without_role(role="chance", variables="X", inplace=True)
    with pytest.raises(ValueError, match="Node 'X' must have exactly one of the roles"):
        cid.check_model()


def test_check_model_utility_rules():
    cid = CausalInfluenceDiagram([("Utility", "Outcome")], utility_nodes=["Utility"])
    with pytest.raises(ValueError, match="Utility nodes must be leaves"):
        cid.check_model()

    cid = CausalInfluenceDiagram([("X", "Utility")], utility_nodes=["Utility"], latents=["Utility"])
    with pytest.raises(ValueError, match="Utility nodes cannot be latent"):
        cid.check_model()


def test_check_model_parameters():
    cid = CausalInfluenceDiagram()
    cid.add_node("X")

    with pytest.raises(ValueError, match="No probability parameterization assigned"):
        cid.check_model()

    cid.set_probabilities("X", BaseParameter())
    with pytest.raises(ValueError, match="The probability parameterization assigned to node 'X' is not fitted"):
        cid.check_model()


def test_check_model_parent_changes():
    cid = CausalInfluenceDiagram([("X", "Y")], decision_nodes=["Y"], latents=["X"])
    cid.set_probabilities("X", parameter("X", [0, 1], {(): [0.5, 0.5]}))
    cid.set_policy("Y", parameter("Y", [0, 1], {(0,): [0.5, 0.5], (1,): [0.5, 0.5]}, ["X"]))

    cid.add_node("Z")
    cid.add_edge("Z", "Y")
    cid.set_probabilities("Z", parameter("Z", [0, 1], {(): [0.5, 0.5]}))

    with pytest.raises(ValueError, match="evidence .* does not match the parents of node 'Y'"):
        cid.check_model()


def test_copy():
    cid = CausalInfluenceDiagram(
        [("X", "Y"), ("Y", "Utility")],
        decision_nodes=["Y"],
        utility_nodes=["Utility"],
        latents=["X"],
    )
    cid.set_probabilities("X", parameter("X", [0, 1], {(): [0.5, 0.5]}))
    cid.set_policy("Y", parameter("Y", [0, 1], {(0,): [0.5, 0.5], (1,): [0.5, 0.5]}, ["X"]))
    cid.set_utility("Utility", lambda values: 10.0 * values["Y"])

    copied = cid.copy()
    assert copied.get_role_dict() == cid.get_role_dict()
    samples = cid.simulate(n_samples=5, rng=1)
    pd.testing.assert_frame_equal(samples, copied.simulate(n_samples=5, rng=1))
    assert set(samples["Utility"]) <= {0.0, 10.0}


def test_simulate_parameters():
    cid = CausalInfluenceDiagram()
    cid.add_node("X")

    with pytest.raises(ValueError, match="No probability parameterization assigned"):
        cid.simulate(n_samples=1)

    cid.set_probabilities("X", BaseParameter())
    with pytest.raises(ValueError, match="The probability parameterization assigned to node 'X' is not fitted"):
        cid.simulate(n_samples=1)


def test_simulate_parent_changes():
    cid = CausalInfluenceDiagram([("X", "Y")], decision_nodes=["Y"], latents=["X"])
    cid.set_probabilities("X", parameter("X", [0, 1], {(): [0.5, 0.5]}))
    cid.set_policy("Y", parameter("Y", [0, 1], {(0,): [0.5, 0.5], (1,): [0.5, 0.5]}, ["X"]))

    cid.add_node("Z")
    cid.add_edge("Z", "Y")
    cid.set_probabilities("Z", parameter("Z", [0, 1], {(): [0.5, 0.5]}))

    with pytest.raises(ValueError, match="evidence .* does not match the parents of node 'Y'"):
        cid.simulate(n_samples=5, rng=1)


def test_simulate():
    cid = CausalInfluenceDiagram(
        ebunch=[
            ("Weather", "Treatment"),
            ("Weather", "Health"),
            ("Treatment", "Health"),
            ("Health", "HealthUtility"),
            ("Treatment", "TreatmentUtility"),
        ],
        decision_nodes=["Treatment"],
        utility_nodes=["HealthUtility", "TreatmentUtility"],
    )
    cid.set_probabilities(
        "Weather",
        parameter("Weather", ["sun", "rain"], {(): [0.5, 0.5]}),
    )
    cid.set_policy(
        "Treatment",
        parameter(
            "Treatment",
            ["control", "drug"],
            {("rain",): [1.0, 0.0], ("sun",): [0.0, 1.0]},
            ["Weather"],
        ),
    )
    cid.set_probabilities(
        "Health",
        parameter(
            "Health",
            ["well", "ill"],
            {
                ("control", "rain"): [0.6, 0.4],
                ("control", "sun"): [0.9, 0.1],
                ("drug", "rain"): [0.7, 0.3],
                ("drug", "sun"): [0.95, 0.05],
            },
            ["Treatment", "Weather"],
        ),
    )
    cid.set_utility(
        "HealthUtility",
        lambda values: pd.Series(np.where(values["Health"] == "well", 10.0, 0.0), index=values.index),
    )
    cid.set_utility("TreatmentUtility", lambda values: -2.0 * (values["Treatment"] == "drug"))

    samples = cid.simulate(n_samples=100, rng=12)
    repeated = cid.simulate(n_samples=100, rng=12)

    pd.testing.assert_frame_equal(samples, repeated)
    assert set(samples["Treatment"]) == {"control", "drug"}
    assert set(samples["HealthUtility"]) <= {0.0, 10.0}
    assert set(samples["TreatmentUtility"]) <= {0.0, -2.0}
    assert samples[["HealthUtility", "TreatmentUtility"]].sum(axis=1).notna().all()


@pytest.mark.parametrize(
    ("utility", "message"),
    [
        (lambda values: np.zeros(len(values) + 1), "one value per row"),
        (lambda values: np.full((len(values), 2), 1.0), "one-dimensional"),
        (lambda values: ["not numeric"] * len(values), "numeric"),
    ],
)
def test_simulate_utility_outputs(utility, message):
    cid = CausalInfluenceDiagram()
    cid.add_node("Utility", role="utility")
    cid.set_utility("Utility", utility)

    with pytest.raises(ValueError, match=message):
        cid.simulate(n_samples=2)


def test_simulate_tabular_cpd():
    pytest.importorskip("skpro")
    from pgmpy.parameterization import TabularCPD

    cid = CausalInfluenceDiagram()
    cid.add_node("X")
    cid.set_probabilities("X", TabularCPD.from_values("X", 2, [[0.5], [0.5]]))

    assert len(cid.simulate(n_samples=5, rng=0)) == 5
