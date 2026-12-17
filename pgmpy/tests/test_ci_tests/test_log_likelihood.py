import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pgmpy.ci_tests import GSq, LogLikelihood, ModifiedLogLikelihood, PowerDivergence


@pytest.fixture
def test_ll():
    df_adult = pd.read_csv("pgmpy/tests/test_estimators/testdata/adult.csv")
    test = LogLikelihood(data=df_adult)

    return test


def test_discrete_tests(test_ll):
    assert not test_ll("Age", "Immigrant", [], significance_level=0.05)
    assert not test_ll("Age", "Race", [], significance_level=0.05)
    assert not test_ll("Age", "Sex", [], significance_level=0.05)
    assert not test_ll(
        "Education",
        "HoursPerWeek",
        ["Age", "Immigrant", "Race", "Sex"],
        significance_level=0.05,
    )
    assert test_ll("Immigrant", "Sex", [], significance_level=0.05)
    assert not test_ll("Education", "MaritalStatus", ["Age", "Sex"], significance_level=0.05)


def test_exactly_same_vars():
    x = np.random.choice([0, 1], size=1000)
    y = x.copy()
    df = pd.DataFrame({"x": x, "y": y})

    test = LogLikelihood(data=df)
    test("x", "y", [])
    assert test.dof_ == 1
    assert test.p_value_ == pytest.approx(0, abs=1e-2)


@pytest.mark.parametrize(
    ("test_class", "kwargs", "lambda_"),
    [
        (LogLikelihood, {}, 0),
        (GSq, {}, 0),
        (ModifiedLogLikelihood, {}, -1),
        (PowerDivergence, {"lambda_": 0}, 0),
        (PowerDivergence, {"lambda_": -1}, -1),
    ],
)
@pytest.mark.parametrize(
    "tables",
    [
        [[[30, 15, 0], [20, 10, 0], [0, 0, 0]], [[0, 0, 0], [0, 12, 18], [0, 8, 12]]],
        [[[30, 5, 0], [4, 25, 0], [0, 0, 0]], [[0, 0, 0], [0, 28, 3], [0, 6, 24]]],
        [[[30, 0, 10], [5, 20, 5], [10, 5, 15]], [[20, 5, 5], [10, 15, 5], [5, 10, 15]]],
    ],
    ids=["independent", "dependent", "zero_observed_cell"],
)
def test_empty_conditioning_strata(test_class, kwargs, lambda_, tables):
    rows = [
        (x, y, z, z)
        for z, table in enumerate(tables)
        for x, counts in enumerate(table)
        for y, count in enumerate(counts)
        for _ in range(count)
    ]
    data = pd.DataFrame(rows, columns=["X", "Y", "Z1", "Z2"])

    # Reference: scipy.stats.chi2_contingency on each observed conditioning group.
    with np.errstate(divide="ignore"):
        reference = [
            stats.chi2_contingency(pd.crosstab(group.X, group.Y), lambda_=lambda_)
            for _, group in data.groupby(["Z1", "Z2"])
        ]
    expected_statistic = sum(result.statistic for result in reference)
    expected_dof = sum(result.dof for result in reference)
    expected_p_value = stats.chi2.sf(expected_statistic, expected_dof)

    test = test_class(data=data, **kwargs)
    independent = test("X", "Y", ["Z1", "Z2"], significance_level=0.05)

    assert test.statistic_ == pytest.approx(expected_statistic)
    assert test.dof_ == expected_dof
    assert test.p_value_ == pytest.approx(expected_p_value)
    assert independent == bool(expected_p_value >= 0.05)
