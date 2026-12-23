import pandas as pd
import pytest

from pgmpy.causal_discovery._base import BaseCausalDiscovery
from pgmpy.tests.test_causal_discovery import check_causal_discovery


def test_fails_without_inheritance():
    class BadEstimator:
        pass

    with pytest.raises(TypeError):
        check_causal_discovery(BadEstimator(), data_type="discrete")


def test_fails_without_fit():
    class NoFitEstimator(BaseCausalDiscovery):
        pass

    with pytest.raises(AssertionError):
        check_causal_discovery(NoFitEstimator(), data_type="discrete")


def test_fails_without_causal_graph():
    class NoCausalGraphEstimator(BaseCausalDiscovery):
        def _fit(self, X: pd.DataFrame):
            return self

    with pytest.raises(AssertionError):
        check_causal_discovery(NoCausalGraphEstimator(), data_type="discrete")


def test_expected_failed_checks_are_added():
    from pgmpy.causal_discovery import FCI

    with pytest.raises(ValueError):
        check_causal_discovery(FCI(show_progress=False), data_type="discrete")

    check_causal_discovery(
        FCI(show_progress=False),
        data_type="discrete",
        expected_failed_checks={
            "check_n_features_in_after_fitting": "No default metric supports PAG.",
            "check_pipeline_consistency": "Calls score(X), which has no default metric supporting PAG.",
        },
    )


def test_fails_for_unsupported_data_type():
    from pgmpy.causal_discovery import ChowLiu

    with pytest.raises(ValueError, match="data_type"):
        check_causal_discovery(ChowLiu(), data_type="continuous")
