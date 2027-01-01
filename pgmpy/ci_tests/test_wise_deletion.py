import pandas as pd

from ._base import BaseCITest, _CITestResult


class TestWiseDeletion(BaseCITest):
    """
    Apply test-wise deletion before running a conditional independence test.

    For each query, rows missing any of the queried variables are removed, and
    a new instance of the supplied CI test is evaluated on the remaining data.

    Parameters
    ----------
    data : pandas.DataFrame
        Dataset in which to test conditional independence.
    test : BaseCITest subclass
        Data-dependent CI test class to instantiate for each query.
    test_kwargs : dict, optional
        Additional keyword arguments passed to ``test`` when each instance is
        created.
    use_cache : bool, default=True
        Whether to cache results for repeated queries.

    Attributes
    ----------
    statistic_ : float or None
        Statistic returned by the wrapped CI test for the most recent query.
    p_value_ : float
        P-value returned by the wrapped CI test for the most recent query.
    effect_size_ : float
        Effect size returned by the wrapped CI test for the most recent query.
    test-specific attributes : object
        Extra attributes from the wrapped test are exposed on this instance.

    Raises
    ------
    TypeError
        If ``test`` is not a ``BaseCITest`` subclass.
    ValueError
        If ``test`` is not provided, does not require data, or fewer than two
        complete rows remain for a query.

    Examples
    --------
    >>> import pandas as pd
    >>> from pgmpy.ci_tests import Pearsonr, TestWiseDeletion
    >>> data = pd.DataFrame({"X": [1, 2, 3, 4], "Y": [1.1, 2.2, 2.8, 4.1]})
    >>> test = TestWiseDeletion(data=data, test=Pearsonr)
    >>> test("X", "Y")
    False

    References
    ----------
    - :footcite:t:`witte_foraita_didelez_2022`
    """

    __test__ = False

    _tags = {
        "name": "test_wise_deletion",
        "data_types": ["discrete", "continuous", "mixed"],
        "default_for": None,
        "requires_data": True,
        "is_symmetric": False,
        "capability:conditioning": True,
        "assumption:linearity": False,
        "assumption:additive_noise": False,
        "assumption:gaussian_noise": False,
    }

    def __init__(
        self,
        data: pd.DataFrame,
        test: type[BaseCITest] | None = None,
        test_kwargs: dict | None = None,
        use_cache: bool = True,
    ):
        if test is None:
            raise ValueError("`test` must be provided to TestWiseDeletion.")
        if not isinstance(test, type) or not issubclass(test, BaseCITest):
            raise TypeError("`test` must be a BaseCITest subclass.")
        if not test.get_class_tag("requires_data", tag_value_default=True):
            raise ValueError(f"`test` ({test.__name__}) must have requires_data=True.")

        self.data = data
        self.test = test
        self.test_kwargs = {} if test_kwargs is None else test_kwargs.copy()
        super().__init__(use_cache=use_cache)
        self._result_attribute_names = set()

        tag_names = (
            "data_types",
            "is_symmetric",
            "capability:conditioning",
            "assumption:linearity",
            "assumption:additive_noise",
            "assumption:gaussian_noise",
        )
        self.set_tags(**{tag: test.get_class_tag(tag) for tag in tag_names})

    def run_test(self, X: str, Y: str, Z: list) -> tuple[float | None, float]:
        for name in self._result_attribute_names:
            if hasattr(self, name):
                delattr(self, name)
        self._result_attribute_names.clear()

        result = super().run_test(X=X, Y=Y, Z=Z)
        self._result_attribute_names = {
            name for name in vars(self) if name.endswith("_") and name not in {"statistic_", "p_value_", "effect_size_"}
        }
        return result

    def _compute_result(self, X: str, Y: str, Z: list):
        variables = [X, Y, *Z]
        test_data = self.data.loc[:, variables].dropna()
        if len(test_data) < 2:
            raise ValueError(
                f"Test-wise deletion left {len(test_data)} complete row(s) for "
                f"({X}, {Y} | {Z}); at least 2 are required."
            )

        test = self.test(data=test_data, **self.test_kwargs)
        test.run_test(X=X, Y=Y, Z=Z)

        attributes = {
            name: value
            for name, value in vars(test).items()
            if name.endswith("_") and name not in {"statistic_", "p_value_", "effect_size_"}
        }
        return _CITestResult(
            statistic=test.statistic_,
            p_value=test.p_value_,
            effect_size=test.effect_size_,
            attributes=attributes,
        )
