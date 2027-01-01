import numpy as np
import pandas as pd
import pytest

from pgmpy.ci_tests import (
    GCM,
    HSIC,
    KCI,
    BaseCITest,
    ChiSquare,
    FisherZ,
    GeneralizedCov,
    GSq,
    HotellingLawley,
    IndependenceMatch,
    LogLikelihood,
    ModifiedLogLikelihood,
    Pearsonr,
    PearsonrEquivalence,
    PillaiTrace,
    PowerDivergence,
    RoysLargestRoot,
    WilksLambda,
    get_ci_test,
)
from pgmpy.ci_tests import TestWiseDeletion as TestWiseDeletionCITest
from pgmpy.ci_tests._base import _CITestResult

CONTINUOUS_TESTS = [
    pytest.param(Pearsonr, [], {}, id="pearsonr"),
    pytest.param(FisherZ, [], {}, id="fisher-z"),
    pytest.param(PearsonrEquivalence, [], {}, id="pearsonr-equivalence"),
    pytest.param(GCM, [], {}, id="gcm"),
    pytest.param(GeneralizedCov, [], {"n_permutations": 20, "rng": 42}, id="generalized-cov"),
    pytest.param(HotellingLawley, [], {}, id="hotelling-lawley"),
    pytest.param(HSIC, [], {"n_permutations": 10, "rng": 42}, id="hsic"),
    pytest.param(KCI, ["Z"], {}, id="kci"),
    pytest.param(PillaiTrace, [], {}, id="pillai-trace"),
    pytest.param(RoysLargestRoot, [], {}, id="roys-largest-root"),
    pytest.param(WilksLambda, [], {}, id="wilks-lambda"),
]

DISCRETE_TESTS = [
    pytest.param(ChiSquare, [], {}, id="chi-square"),
    pytest.param(GSq, [], {}, id="g-squared"),
    pytest.param(LogLikelihood, [], {}, id="log-likelihood"),
    pytest.param(ModifiedLogLikelihood, [], {}, id="modified-log-likelihood"),
    pytest.param(PowerDivergence, [], {}, id="power-divergence"),
]


def _continuous_data():
    rng = np.random.default_rng(seed=42)
    data = pd.DataFrame(rng.standard_normal((60, 4)), columns=["X", "Y", "Z", "unused"])
    data.loc[0, "X"] = np.nan
    data.loc[1, "Y"] = np.nan
    data.loc[2, "Z"] = np.nan
    data.loc[3, "unused"] = np.nan
    return data


def _discrete_data():
    rng = np.random.default_rng(seed=42)
    data = pd.DataFrame(
        {
            "X": rng.choice(["a", "b", "c"], size=60),
            "Y": rng.choice(["a", "b", "c"], size=60),
            "Z": rng.choice(["a", "b"], size=60),
            "unused": rng.choice(["a", "b"], size=60),
        }
    )
    data.loc[0, "X"] = None
    data.loc[1, "Y"] = None
    data.loc[2, "unused"] = None
    return data


def test_test_wise_deletion_matches_complete_case_result():
    rng = np.random.default_rng(seed=42)
    data = pd.DataFrame(rng.standard_normal((30, 4)), columns=["X", "Y", "Z", "unused"])
    data.loc[2, "X"] = np.nan
    data.loc[4, "Y"] = np.nan
    data.loc[6, "Z"] = np.nan
    data.loc[[0, 5], "unused"] = np.nan
    complete_data = data.loc[:, ["X", "Y", "Z"]].dropna()
    expected = Pearsonr(data=complete_data)
    expected.run_test("X", "Y", ["Z"])

    test = TestWiseDeletionCITest(data=data, test=Pearsonr, test_kwargs={"use_cache": False})
    test.run_test("X", "Y", ["Z"])

    assert test.statistic_ == expected.statistic_
    assert test.p_value_ == expected.p_value_
    assert test.effect_size_ == expected.effect_size_
    assert test.dof_ == expected.dof_


def test_test_wise_deletion_copies_test_tags():
    test = TestWiseDeletionCITest(data=pd.DataFrame({"X": [1, 2], "Y": [2, 1]}), test=Pearsonr)

    assert test.get_tag("data_types") == Pearsonr.get_class_tag("data_types")
    assert test.get_tag("is_symmetric") == Pearsonr.get_class_tag("is_symmetric")
    assert test.get_tag("capability:conditioning") == Pearsonr.get_class_tag("capability:conditioning")
    assert test.get_tag("assumption:linearity") == Pearsonr.get_class_tag("assumption:linearity")
    assert test.get_tag("assumption:additive_noise") == Pearsonr.get_class_tag("assumption:additive_noise")
    assert test.get_tag("assumption:gaussian_noise") == Pearsonr.get_class_tag("assumption:gaussian_noise")
    assert TestWiseDeletionCITest.get_class_tag("name") == "test_wise_deletion"
    assert TestWiseDeletionCITest.get_class_tag("default_for") is None


def test_test_wise_deletion_passes_kwargs_and_extra_attributes():
    class StatefulTest(BaseCITest):
        _tags = {"data_types": ["continuous"], "capability:conditioning": True}

        def __init__(self, data, marker, use_cache=True):
            self.data = data
            self.marker = marker
            super().__init__(use_cache=use_cache)

        def _compute_result(self, X, Y, Z):
            self.marker_ = self.marker
            rows = len(self.data)
            return _CITestResult(
                statistic=rows,
                p_value=0.5,
                effect_size=0.0,
                attributes={"rows_": rows},
            )

    data = pd.DataFrame({"X": [1, np.nan, 3, 5, 6], "Y": [2, 4, 6, 8, 10]})
    test = TestWiseDeletionCITest(
        data=data,
        test=StatefulTest,
        test_kwargs={"marker": "forwarded"},
    )
    test.run_test("X", "Y", [])

    assert test.marker_ == "forwarded"
    assert test.rows_ == 4


def test_test_wise_deletion_rejects_data_free_test():
    with pytest.raises(ValueError, match="requires_data=True"):
        TestWiseDeletionCITest(data=pd.DataFrame({"X": [1], "Y": [2]}), test=IndependenceMatch)


def test_test_wise_deletion_rejects_too_few_complete_rows():
    data = pd.DataFrame({"X": [1, 2, np.nan], "Y": [2, np.nan, 3]})
    test = TestWiseDeletionCITest(data=data, test=Pearsonr)

    with pytest.raises(ValueError, match="at least 2 are required"):
        test.run_test("X", "Y", [])


def test_test_wise_deletion_requires_test_class():
    data = pd.DataFrame({"X": [1, 2], "Y": [2, 1]})
    with pytest.raises(TypeError, match="BaseCITest subclass"):
        TestWiseDeletionCITest(data=data, test=Pearsonr(data=data))


def test_test_wise_deletion_requires_test_when_selected_by_name():
    data = pd.DataFrame({"X": [1.0, 2.0], "Y": [2.0, 1.0]})

    with pytest.raises(ValueError, match="`test` must be provided"):
        get_ci_test(test="test_wise_deletion", data=data)


@pytest.mark.parametrize(("test_class", "Z", "test_kwargs"), CONTINUOUS_TESTS)
def test_test_wise_deletion_matches_manual_complete_cases_for_continuous_tests(test_class, Z, test_kwargs):
    data = _continuous_data()
    query_columns = ["X", "Y", *Z]
    complete_data = data.loc[:, query_columns].dropna()

    expected = test_class(data=complete_data, **test_kwargs)
    expected.run_test("X", "Y", Z)

    test = TestWiseDeletionCITest(data=data, test=test_class, test_kwargs=test_kwargs)
    test.run_test("X", "Y", Z)

    np.testing.assert_allclose(
        [test.statistic_, test.p_value_, test.effect_size_],
        [expected.statistic_, expected.p_value_, expected.effect_size_],
        equal_nan=True,
    )


@pytest.mark.parametrize(("test_class", "Z", "test_kwargs"), DISCRETE_TESTS)
def test_test_wise_deletion_matches_manual_complete_cases_for_discrete_tests(test_class, Z, test_kwargs):
    data = _discrete_data()
    query_columns = ["X", "Y", *Z]
    complete_data = data.loc[:, query_columns].dropna()

    expected = test_class(data=complete_data, **test_kwargs)
    expected.run_test("X", "Y", Z)

    test = TestWiseDeletionCITest(data=data, test=test_class, test_kwargs=test_kwargs)
    test.run_test("X", "Y", Z)

    np.testing.assert_allclose(
        [test.statistic_, test.p_value_, test.effect_size_],
        [expected.statistic_, expected.p_value_, expected.effect_size_],
        equal_nan=True,
    )


def test_test_wise_deletion_small_sample_matches_manual_complete_cases():
    rng = np.random.default_rng(seed=42)
    data = pd.DataFrame(rng.standard_normal((3, 3)), columns=["X", "Y", "Z"])
    complete_data = data.loc[:, ["X", "Y", "Z"]].dropna()

    expected = FisherZ(data=complete_data)
    test = TestWiseDeletionCITest(data=data, test=FisherZ)

    with pytest.warns(RuntimeWarning, match="invalid value encountered in sqrt"):
        expected.run_test("X", "Y", ["Z"])
    with pytest.warns(RuntimeWarning, match="invalid value encountered in sqrt"):
        test.run_test("X", "Y", ["Z"])

    np.testing.assert_allclose(
        [test.statistic_, test.p_value_, test.effect_size_],
        [expected.statistic_, expected.p_value_, expected.effect_size_],
        equal_nan=True,
    )


def test_test_wise_deletion_accepts_minimum_fisher_z_rows():
    rng = np.random.default_rng(seed=42)
    data = pd.DataFrame(rng.standard_normal((5, 3)), columns=["X", "Y", "Z"])
    test = TestWiseDeletionCITest(data=data, test=FisherZ)

    test.run_test("X", "Y", ["Z"])

    assert np.isfinite(test.statistic_)
    assert np.isfinite(test.p_value_)


def test_test_wise_deletion_supports_nullable_dtypes():
    data = pd.DataFrame(
        {
            "X": pd.Series([1, 0, 1, 1, pd.NA, 0, 0, 1], dtype="Int64"),
            "Y": pd.Series([0, 1, 0, 1, 1, pd.NA, 1, 0], dtype="Int64"),
        }
    )
    complete_data = data.dropna()
    expected = ChiSquare(data=complete_data)
    expected.run_test("X", "Y", [])

    test = TestWiseDeletionCITest(data=data, test=ChiSquare)
    test.run_test("X", "Y", [])

    assert test.p_value_ == expected.p_value_
    assert test.effect_size_ == expected.effect_size_


def test_test_wise_deletion_supports_nullable_float_dtypes():
    data = pd.DataFrame(
        {
            "X": pd.Series([1.0, 2.0, pd.NA, 4.0, 5.0, 6.0], dtype="Float64"),
            "Y": pd.Series([2.0, 1.0, 3.0, 5.0, 4.0, 8.0], dtype="Float64"),
        }
    )
    complete_data = data.dropna()
    expected = Pearsonr(data=complete_data)
    expected.run_test("X", "Y", [])

    test = TestWiseDeletionCITest(data=data, test=Pearsonr)
    test.run_test("X", "Y", [])

    assert test.statistic_ == expected.statistic_
    assert test.p_value_ == expected.p_value_
    assert test.effect_size_ == expected.effect_size_


def test_test_wise_deletion_handles_one_observed_category():
    data = pd.DataFrame(
        {
            "X": pd.Series(["a", "a", "a", "a", pd.NA, pd.NA], dtype="category"),
            "Y": pd.Series(["a", "b", "a", "b", "a", "b"], dtype="category"),
        }
    )
    complete_data = data.dropna()
    expected = ChiSquare(data=complete_data)
    expected.run_test("X", "Y", [])

    test = TestWiseDeletionCITest(data=data, test=ChiSquare)
    test.run_test("X", "Y", [])

    assert test.statistic_ == expected.statistic_
    assert np.isnan(test.p_value_)
    assert test.effect_size_ == expected.effect_size_


def test_test_wise_deletion_clears_previous_query_attributes():
    class ConditionalAttributeTest(BaseCITest):
        _tags = {"data_types": ["continuous"], "capability:conditioning": True}

        def __init__(self, data, use_cache=True):
            self.data = data
            super().__init__(use_cache=use_cache)

        def _compute_result(self, X, Y, Z):
            attributes = {}
            if X == "A":
                attributes["query_attribute_"] = "first query"
            return _CITestResult(
                statistic=1.0,
                p_value=0.5,
                effect_size=0.0,
                attributes=attributes,
            )

    data = pd.DataFrame(
        {
            "A": [1, 2, 3, 4],
            "B": [2, 1, 4, 3],
            "C": [3, 4, 1, 2],
            "D": [4, 3, 2, 1],
        }
    )
    test = TestWiseDeletionCITest(data=data, test=ConditionalAttributeTest)
    test.run_test("A", "B", [])
    assert test.query_attribute_ == "first query"

    test.run_test("C", "D", [])
    assert not hasattr(test, "query_attribute_")

    test.run_test("A", "B", [])
    assert test.query_attribute_ == "first query"
