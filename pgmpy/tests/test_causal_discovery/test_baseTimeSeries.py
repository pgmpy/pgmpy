import numpy as np
import pandas as pd
import pytest
from skbase.lookup import all_objects

from pgmpy.causal_discovery import PCMCI, ExpertKnowledge
from pgmpy.causal_discovery._baseTimeSeries import BaseTimeSeriesCausalDiscovery


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    index = pd.MultiIndex.from_product(
        [["A", "B"], range(100)],
        names=["series_id", "time"],
    )
    return pd.DataFrame(
        rng.normal(size=(200, 2)),
        index=index,
        columns=["X", "Y"],
    )


def test_fit_rejects_non_dataframe(data):
    with pytest.raises(TypeError, match="DataFrame"):
        PCMCI().fit(data.to_numpy())


def test_fit_rejects_invalid_index(data):
    with pytest.raises(ValueError, match="MultiIndex"):
        PCMCI().fit(data.reset_index(drop=True))

    data.index = pd.MultiIndex.from_product([["A", "B"], range(100), [0]])

    with pytest.raises(ValueError, match="MultiIndex"):
        PCMCI().fit(data)


def test_fit_rejects_duplicate_time_points(data):
    data = pd.concat([data, data.iloc[[0]]])

    with pytest.raises(ValueError, match="duplicate"):
        PCMCI().fit(data)


@pytest.mark.parametrize("index_value", [(None, 0), ("A", None)])
def test_fit_rejects_missing_index_values(data, index_value):
    index = data.index.tolist()
    index[0] = index_value
    data.index = pd.MultiIndex.from_tuples(index)

    with pytest.raises(ValueError, match="missing"):
        PCMCI().fit(data)


def test_fit_rejects_invalid_variable_names(data):
    data.columns = ["X", "X"]

    with pytest.raises(ValueError, match="unique"):
        PCMCI().fit(data)

    data.columns = [0, 1]

    with pytest.raises(TypeError, match="strings"):
        PCMCI().fit(data)


def test_fit_rejects_non_numeric_data(data):
    data["X"] = "invalid"

    with pytest.raises(TypeError, match="numeric"):
        PCMCI().fit(data)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_fit_rejects_non_finite_values(data, value):
    data.iloc[0, 0] = value

    with pytest.raises(ValueError):
        PCMCI().fit(data)


def test_fit_rejects_complex_data(data):
    data["X"] = data["X"].astype(complex) + 1j

    with pytest.raises(ValueError):
        PCMCI().fit(data)


def test_fit_rejects_constant_column(data):
    data["X"] = 1.0

    with pytest.raises(ValueError, match="Variable 'X' is constant"):
        PCMCI().fit(data)


def test_fit_rejects_empty_data(data):
    with pytest.raises(ValueError):
        PCMCI().fit(data.iloc[:0])

    with pytest.raises(ValueError):
        PCMCI().fit(data.iloc[:, :0])


@pytest.mark.parametrize(
    ("min_lag", "max_lag"),
    [
        (-1, 2),
        (0, -1),
        (3, 2),
        (0.5, 2),
        (0, 1.5),
        (True, 2),
        (0, False),
        ("1", 2),
    ],
)
def test_fit_rejects_invalid_lag_bounds(data, min_lag, max_lag):
    with pytest.raises(ValueError):
        PCMCI(min_lag=min_lag, max_lag=max_lag).fit(data)


def test_fit_rejects_insufficient_observations(data):
    with pytest.raises(ValueError, match="max_lag"):
        PCMCI(max_lag=100).fit(data)

    data = data.drop(index=[("B", t) for t in range(2, 100)])

    with pytest.raises(ValueError, match="max_lag"):
        PCMCI(max_lag=2).fit(data)


# @pytest.mark.parametrize("expert_knowledge", [{}, [], "invalid", 1])
# def test_fit_rejects_invalid_expert_knowledge(data, expert_knowledge):
#     with pytest.raises(TypeError, match="expert_knowledge"):
#         PCMCI(expert_knowledge=expert_knowledge).fit(data)


def test_expert_knowledge_parameter():
    expert_knowledge = ExpertKnowledge(required_edges=[("X", "Y")])

    estimator = PCMCI(expert_knowledge=expert_knowledge)

    assert estimator.expert_knowledge is expert_knowledge


def test_fit_multiple_time_series(data):
    pytest.importorskip("tigramite")

    estimator = PCMCI().fit(data)

    assert estimator.n_series_ == 2
    assert estimator.n_observations_ == 200
    assert estimator.n_features_in_ == 2
    assert estimator.feature_names_in_.tolist() == ["X", "Y"]
    assert estimator.series_ids_.tolist() == ["A", "B"]
    assert estimator.series_lengths_ == {"A": 100, "B": 100}

    pd.testing.assert_frame_equal(estimator.series_data_["A"], data.loc["A"])
    pd.testing.assert_frame_equal(estimator.series_data_["B"], data.loc["B"])


def test_fit_single_time_series(data):
    pytest.importorskip("tigramite")

    estimator = PCMCI().fit(data.loc[["A"]])

    assert estimator.n_series_ == 1
    assert estimator.n_observations_ == 100
    assert estimator.series_lengths_ == {"A": 100}


def test_fit_unequal_length_time_series(data):
    pytest.importorskip("tigramite")

    data = data.drop(index=[("B", t) for t in range(80, 100)])

    estimator = PCMCI().fit(data)

    assert estimator.n_series_ == 2
    assert estimator.n_observations_ == 180
    assert estimator.series_lengths_ == {"A": 100, "B": 80}


def test_fit_sorts_time_series(data):
    pytest.importorskip("tigramite")

    with pytest.warns(UserWarning, match="not sorted"):
        estimator = PCMCI().fit(data.iloc[::-1])

    for series_id in ["A", "B"]:
        pd.testing.assert_frame_equal(
            estimator.series_data_[series_id],
            data.loc[series_id],
        )


def test_fit_preserves_input_data(data):
    pytest.importorskip("tigramite")

    original = data.copy()
    PCMCI().fit(data)

    pd.testing.assert_frame_equal(data, original)


def test_estimators_use_identity_equality_and_hash():
    estimator = PCMCI()

    assert estimator == estimator
    assert PCMCI() != PCMCI()
    assert len({estimator, PCMCI()}) == 2


def test_filter_algorithms_by_tags():
    names = {
        cls.__name__
        for cls in all_objects(
            object_types=BaseTimeSeriesCausalDiscovery,
            package_name="pgmpy.causal_discovery",
            return_names=False,
            filter_tags={
                "data_types": "continuous",
                "capability:multivariate": True,
            },
        )
    }

    assert "PCMCI" in names
