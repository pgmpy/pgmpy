import numpy as np
import pandas as pd
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from pgmpy.base import DAG, PAG
from pgmpy.causal_discovery import FCI, ExpertKnowledge


def expected_failed_checks(estimator):
    return {
        "check_fit_score_takes_y": "Causal discovery estimators do not take y parameter in score method.",
        "check_n_features_in_after_fitting": (
            "Failing for score method (not for fit) because no default metric supports PAG."
        ),
        "check_pipeline_consistency": "Calls score(X), which has no default unsupervised metric supporting PAG.",
    }


@parametrize_with_checks(
    [FCI(show_progress=False)],
    expected_failed_checks=expected_failed_checks,
)
def test_fci_compatibility(estimator, check):
    check(estimator)


COLOMBO_EXAMPLE_2 = [
    ("X3", "X2"),
    ("X3", "X4"),
    ("L1", "X1"),
    ("L1", "X2"),
    ("L2", "X4"),
    ("L2", "X5"),
    ("X2", "X5"),
    ("X4", "X1"),
]


def _fit_oracle(edges, latents, **kwargs):
    dag = DAG(ebunch=edges, latents=latents)
    observed = sorted(set(dag.nodes()) - latents)
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(20, len(observed))), columns=observed)

    def d_separation(X, Y, Z, **kwargs):
        return not dag.is_dconnected(start=X, end=Y, observed=list(Z))

    return FCI(ci_test=d_separation, variant="stable", max_cond_vars=10, show_progress=False, **kwargs).fit(data)


# Expected PAGs from pcalg 2.7.11: dag2pag(list(g = g, jp = johnson.all.pairs.sp(g)), dsepTest, g, L, alpha = 0.9999),
# and the same from fci(..., selectionBias = FALSE) with a d-separation oracle. Both FCI with a d-separation oracle and
# DAG.to_admg().to_mag().to_pag() must give them. The second DAG is Example 2 of Colombo et al. (2012), where only the
# Possible-D-SEP step removes X1 - X5; the third adds X6 to it (their Example 1).
@pytest.mark.parametrize(
    ("edges", "latents", "expected"),
    [
        (
            [("A", "B"), ("L", "B"), ("L", "C"), ("D", "C")],
            {"L"},
            [("A", "B", "o>"), ("B", "C", "<>"), ("D", "C", "o>")],
        ),
        (
            COLOMBO_EXAMPLE_2,
            {"L1", "L2"},
            [
                ("X1", "X2", "<>"),
                ("X2", "X5", "->"),
                ("X3", "X2", "o>"),
                ("X3", "X4", "o>"),
                ("X4", "X1", "->"),
                ("X4", "X5", "<>"),
            ],
        ),
        (
            COLOMBO_EXAMPLE_2 + [("X2", "X6"), ("X3", "X6"), ("X4", "X6"), ("X5", "X6")],
            {"L1", "L2"},
            [
                ("X1", "X2", "<>"),
                ("X2", "X5", "->"),
                ("X2", "X6", "->"),
                ("X3", "X2", "o>"),
                ("X3", "X4", "o>"),
                ("X3", "X6", "->"),
                ("X4", "X1", "->"),
                ("X4", "X5", "<>"),
                ("X4", "X6", "o>"),
                ("X5", "X6", "o>"),
            ],
        ),
    ],
    ids=["confounded_colliders", "colombo_example_2", "colombo_example_1"],
)
def test_fit_oracle(edges, latents, expected):
    fci = _fit_oracle(edges=edges, latents=latents)
    pag = DAG(ebunch=edges, latents=latents).to_admg().to_mag().to_pag()

    assert fci.causal_graph_ == PAG(edge_list=expected)
    assert pag == PAG(edge_list=expected)


@pytest.mark.parametrize("orient_rule", [None, "pvalue", "effect"])
def test_fit_data(orient_rule):
    rng = np.random.default_rng(0)
    L1, L2, X3 = rng.normal(size=(3, 5000))
    X2 = 0.8 * X3 + 1.2 * L1 + rng.normal(size=5000)
    X4 = 0.7 * X3 + 1.1 * L2 + rng.normal(size=5000)
    data = pd.DataFrame(
        {
            "X1": 0.9 * X4 + 1.3 * L1 + rng.normal(size=5000),
            "X2": X2,
            "X3": X3,
            "X4": X4,
            "X5": 0.9 * X2 + 1.2 * L2 + rng.normal(size=5000),
        }
    )

    fci = FCI(ci_test="fisher_z", orient_rule=orient_rule, show_progress=False).fit(data)

    # Reference amat.pag from pcalg 2.7.11: fci(list(C = cor(data), n = nrow(data)), gaussCItest, alpha = 0.01,
    # skel.method = "stable", m.max = 5, selectionBias = FALSE)@amat. causal-learn 0.1.4.8:
    # fci(data, "fisherz", 0.01, depth=5) gives the same PAG.
    expected = [[0, 2, 0, 3, 0], [2, 0, 1, 0, 2], [0, 2, 0, 2, 0], [2, 0, 1, 0, 2], [0, 3, 0, 2, 0]]
    np.testing.assert_array_equal(fci.adjacency_matrix_.to_numpy(), expected)
    assert fci.separating_sets_[frozenset(("X1", "X5"))] == ("X2", "X3", "X4")
    assert fci.get_tag("data_types") == ["continuous"]
    assert fci.get_tag("assumption:causal_sufficiency") is False


@pytest.mark.parametrize(
    ("expert_knowledge", "expected"),
    [
        (ExpertKnowledge(), [("X", "Y", "oo"), ("Y", "Z", "oo")]),
        (ExpertKnowledge(temporal_order=[["X"], ["Y"], ["Z"]]), [("X", "Y", "o>"), ("Y", "Z", "->")]),
        (ExpertKnowledge(required_edges=[("X", "Y")]), [("X", "Y", "->"), ("Y", "Z", "->")]),
        (ExpertKnowledge(forbidden_edges=[("X", "Y"), ("Y", "X")]), [("Y", "Z", "oo")]),
    ],
    ids=["none", "temporal_order", "required_edges", "forbidden_edges"],
)
def test_fit_expert_knowledge(expert_knowledge, expected):
    fci = _fit_oracle(edges=[("X", "Y"), ("Y", "Z")], latents=set(), expert_knowledge=expert_knowledge)

    assert sorted(fci.causal_graph_.get_edges(data=True)) == expected
    assert list(fci.causal_graph_.nodes()) == ["X", "Y", "Z"]


def test_orient_rule_validation_and_cyclic_expert_knowledge():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = x + rng.normal(size=200)
    z = y + rng.normal(size=200)
    data = pd.DataFrame({"X": x, "Y": y, "Z": z})

    with pytest.raises(ValueError, match="orient_rule"):
        FCI(ci_test="fisher_z", orient_rule="invalid", show_progress=False).fit(data)

    with pytest.raises(ValueError, match="BaseCITest"):
        _fit_oracle(edges=[("X", "Y"), ("Y", "Z")], latents=set(), orient_rule="pvalue")

    ek = ExpertKnowledge(required_edges=[("X", "Y"), ("Y", "Z"), ("Z", "X")])
    with pytest.warns(UserWarning, match="directed cycle"):
        fci = FCI(ci_test="fisher_z", expert_knowledge=ek, show_progress=False).fit(data)
    assert not fci.causal_graph_.has_directed_cycle()
