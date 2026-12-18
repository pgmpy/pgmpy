import numpy as np
import pandas as pd
import pytest

from pgmpy.causal_discovery import PCMCI


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    series = []

    for _ in range(2):
        x = rng.normal(size=500)
        y = rng.normal(scale=0.3, size=500)
        y[1:] += 0.9 * x[:-1]

        series.append(pd.DataFrame({"X": x, "Y": y}))

    return pd.concat(
        series,
        keys=["A", "B"],
        names=["series_id", "time"],
    )


@pytest.mark.parametrize(
    "significance_level",
    [
        0,
        1,
        -0.1,
        1.1,
        True,
        np.nan,
        np.inf,
        [],
        (),
        [0.05, 1.1],
        [0.05, False],
    ],
)
def test_fit_rejects_invalid_significance_level(data, significance_level):
    with pytest.raises(ValueError, match="significance_level"):
        PCMCI(significance_level=significance_level).fit(data)


@pytest.mark.parametrize(
    "significance_level",
    ["invalid", 0.1j, [0.05, "invalid"]],
)
def test_fit_rejects_non_numeric_significance_level(data, significance_level):
    with pytest.raises(TypeError, match="significance_level"):
        PCMCI(significance_level=significance_level).fit(data)


def test_fit_rejects_invalid_testing_method(data):
    with pytest.raises(ValueError, match="testing_method"):
        PCMCI(testing_method="invalid").fit(data)


@pytest.mark.parametrize("max_lag", [1, 2, 3])
def test_fit_returns_expected_graph(data, max_lag):
    pytest.importorskip("tigramite")

    estimator = PCMCI(min_lag=1, max_lag=max_lag)

    assert estimator.fit(data) is estimator

    expected_shape = (2, 2, max_lag + 1)

    assert estimator.causal_graph_.shape == expected_shape
    assert estimator.adjacency_matrix_.shape == expected_shape
    assert estimator.p_matrix_.shape == expected_shape
    assert estimator.val_matrix_.shape == expected_shape

    np.testing.assert_array_equal(
        estimator.adjacency_matrix_,
        (estimator.causal_graph_ != "").astype(int),
    )


def test_fit_discovers_lagged_causal_relationship(data):
    pytest.importorskip("tigramite")

    estimator = PCMCI(min_lag=1, max_lag=2).fit(data)

    assert estimator.causal_graph_[0, 1, 1] == "-->"
    assert estimator.adjacency_matrix_[0, 1, 1] == 1
    assert estimator.p_matrix_[0, 1, 1] < 0.05


def test_fit_uses_default_ci_test(data):
    pytest.importorskip("tigramite")

    from tigramite.independence_tests.parcorr import ParCorr

    estimator = PCMCI().fit(data)

    assert isinstance(estimator.tigramite_ci_test_, ParCorr)
    assert estimator.ci_test_ is not None


def test_fit_uses_provided_ci_test(data):
    pytest.importorskip("tigramite")

    from tigramite.independence_tests.parcorr import ParCorr

    ci_test = ParCorr(significance="analytic")
    estimator = PCMCI(ci_test=ci_test).fit(data)

    assert isinstance(estimator.tigramite_ci_test_, ParCorr)
    assert estimator.ci_test is ci_test


@pytest.mark.parametrize(
    "significance_level",
    [0.01, 0.05, [0.01, 0.05], (0.01, 0.05), None],
)
def test_fit_with_valid_significance_level(data, significance_level):
    pytest.importorskip("tigramite")

    estimator = PCMCI(significance_level=significance_level)

    assert estimator.fit(data) is estimator


@pytest.mark.parametrize("testing_method", ["none", "fdr_bh"])
def test_fit_with_multiple_testing_correction(data, testing_method):
    pytest.importorskip("tigramite")

    estimator = PCMCI(testing_method=testing_method)

    assert estimator.fit(data) is estimator


def test_fit_matches_tigramite_results(data):
    pytest.importorskip("tigramite")

    from tigramite.data_processing import DataFrame
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI as TigramitePCMCI

    estimator = PCMCI(
        min_lag=1,
        max_lag=2,
        significance_level=0.05,
        testing_method="fdr_bh",
    ).fit(data)

    tigramite_data = DataFrame(
        data={
            0: data.loc["A"].to_numpy(),
            1: data.loc["B"].to_numpy(),
        },
        var_names=["X", "Y"],
        analysis_mode="multiple",
    )

    results = TigramitePCMCI(
        dataframe=tigramite_data,
        cond_ind_test=ParCorr(),
    ).run_pcmci(
        tau_min=1,
        tau_max=2,
        pc_alpha=0.05,
        fdr_method="fdr_bh",
    )

    np.testing.assert_array_equal(
        estimator.causal_graph_,
        results["graph"],
    )
    np.testing.assert_allclose(
        estimator.p_matrix_,
        results["p_matrix"],
    )
    np.testing.assert_allclose(
        estimator.val_matrix_,
        results["val_matrix"],
    )


def test_refit_updates_causal_graph(data):
    pytest.importorskip("tigramite")

    estimator = PCMCI(min_lag=1, max_lag=2).fit(data)

    estimator.set_params(max_lag=1)
    estimator.fit(data.loc[["A"]])

    assert estimator.n_series_ == 1
    assert estimator.causal_graph_.shape == (2, 2, 2)
    assert estimator.p_matrix_.shape == (2, 2, 2)
    assert estimator.val_matrix_.shape == (2, 2, 2)
