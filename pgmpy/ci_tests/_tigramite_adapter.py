from ._base import BaseCITest, _CITestResult


class TigramiteAdapter(BaseCITest):
    """Expose a Tigramite CI test through pgmpy's CI-test interface."""

    def __init__(
        self,
        ci_test,
        variable_names,
        max_lag=0,
        cut_off="2xmax_lag",
        alpha_or_thres=None,
    ):
        super().__init__()

        if not callable(getattr(ci_test, "run_test", None)):
            raise TypeError("ci_test must expose a callable run_test method.")

        self.ci_test = ci_test
        self.variable_names = variable_names
        self.variable_to_index = {name: index for index, name in enumerate(variable_names)}
        self.max_lag = max_lag
        self.cut_off = cut_off
        self.alpha_or_thres = alpha_or_thres

    def _compute_result(self, X: str, Y: str, Z: list):
        X_test = [(self.variable_to_index[X], 0)]
        Y_test = [(self.variable_to_index[Y], 0)]
        Z_test = [(self.variable_to_index[z], 0) for z in Z] if Z else None

        val, pval = self.ci_test.run_test(
            X=X_test,
            Y=Y_test,
            Z=Z_test,
            max_lag=self.max_lag,
            cut_off=self.cut_off,
            alpha_or_thres=self.alpha_or_thres,
        )

        return _CITestResult(
            statistic=val,
            p_value=pval,
            effect_size=0.05,
        )
