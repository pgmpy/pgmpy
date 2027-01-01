from collections.abc import Hashable

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from pgmpy.structure_score._base import BaseStructureScore
from pgmpy.utils import is_discrete_type, split_by_type


class LogLikelihoodCondGauss(BaseStructureScore):
    r"""
    Log-likelihood score for Bayesian networks with mixed discrete and continuous variables.

    This score is based on conditional Gaussian distributions [1] and supports local families with both discrete and
    continuous variables.

    For a continuous target :math:`C_1` with continuous parents :math:`C_2` and discrete parents :math:`D`, it computes

    .. math::
        \ell(C_1 \mid C_2, D) = \sum_{t=1}^{n} \log \frac{p(c_{1t}, c_{2t} \mid d_t)}{p(c_{2t} \mid d_t)}.

    For a discrete target :math:`D_1` with continuous parents :math:`C` and discrete parents :math:`D_2`, it computes

    .. math::
        \ell(D_1 \mid C, D_2) = \sum_{t=1}^{n} \log \frac{p(c_t \mid d_{1t}, d_{2t}) p(d_{1t}, d_{2t})} {p(c_t \mid
        d_{2t}) p(d_{2t})}.

    The Gaussian densities are estimated from the corresponding grouped samples.

    Parameters
    ----------
    data : pandas.DataFrame
        DataFrame where columns may be discrete or continuous variables.
    state_names : dict, optional
        Dictionary mapping discrete variable names to their possible states.
    max_cache_size : int or None, default=10000
        Maximum number of local scores to cache. If None, the cache is unlimited.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from pgmpy.structure_score import LogLikelihoodCondGauss
    >>> rng = np.random.default_rng(0)
    >>> data = pd.DataFrame(
    ...     {
    ...         "A": rng.normal(size=100),
    ...         "B": rng.integers(0, 2, size=100),
    ...         "C": rng.normal(size=100),
    ...     }
    ... )
    >>> score = LogLikelihoodCondGauss(data)
    >>> round(score.local_score("A", ("B", "C")), 3)
    np.float64(-137.319)

    Raises
    ------
    ValueError
        If the data or variable types are not suitable for conditional Gaussian modeling.

    References
    ----------
    - :footcite:t:`andrews_ramsey_cooper_2018`
    """

    _tags = {
        "name": "ll-cg",
        "data_types": ["discrete", "continuous", "mixed"],
        "default_for": None,
        "assumption:linearity": True,
        "assumption:additive_noise": True,
        "assumption:gaussian_noise": True,
    }

    def __init__(self, data, state_names=None, max_cache_size=10000):
        super().__init__(data, state_names=state_names, max_cache_size=max_cache_size)

    @staticmethod
    def _adjusted_cov(df: pd.DataFrame) -> pd.DataFrame:
        if (df.shape[0] == 1) or (df.shape[0] < len(df.columns)):
            return pd.DataFrame(np.eye(len(df.columns)), index=df.columns, columns=df.columns)

        df_cov = df.cov()
        if np.any(np.isclose(np.linalg.eig(df_cov)[0], 0)):
            df_cov = df_cov + 1e-6
        return df_cov

    @staticmethod
    def _log_density(x: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
        """
        Log-density of the rows of `x` under the Gaussian distribution estimated from `reference`.
        """
        # Step 1: Get the scale of each column. Constant columns and samples too small for a full rank covariance matrix
        #         are not rescaled.
        scale = pd.Series(1.0, index=reference.columns)
        if reference.shape[0] > reference.shape[1]:
            std = reference.std()
            scale = std.where((reference.max() > reference.min()) & (std > 0), 1.0)

        # Step 2: Compute the density on standardized columns, as the singularity checks in `_adjusted_cov` and scipy
        #         use absolute tolerances.
        mean = reference.mean(axis=0)
        log_density = multivariate_normal.logpdf(
            x=(x - mean) / scale,
            mean=np.zeros(len(mean)),
            cov=LogLikelihoodCondGauss._adjusted_cov((reference - mean) / scale),
            allow_singular=True,
        )

        # Step 3: Transform the density back to the original units.
        return log_density - np.log(scale).sum()

    def _cat_parents_product(self, parents: tuple[Hashable, ...]) -> int:
        k = 1
        for pa in parents:
            if is_discrete_type(self.dtypes[pa]):
                n_states = self.data[pa].nunique()
                if n_states > 1:
                    k *= self.data[pa].nunique()
        return k

    def _get_num_parameters(self, variable: Hashable, parents: tuple[Hashable, ...]) -> int:
        n_cont_parents = len(split_by_type(parents, self.dtypes)[0])

        if not is_discrete_type(self.dtypes[variable]):
            k = self._cat_parents_product(parents=parents) * (n_cont_parents + 2)
        else:
            if n_cont_parents == 0:
                k = self._cat_parents_product(parents=parents) * (self.data[variable].nunique() - 1)
            else:
                k = (
                    self._cat_parents_product(parents=parents)
                    * (self.data[variable].nunique() - 1)
                    * (n_cont_parents + 2)
                )

        return k

    def _log_likelihood(self, variable: Hashable, parents: tuple[Hashable, ...]) -> float:
        parent_list = list(parents)
        df = self.data.loc[:, [variable] + parent_list]

        if not is_discrete_type(self.dtypes[variable]):
            c1 = variable
            c2, d = split_by_type(parents, self.dtypes)

            groups = [df] if len(d) == 0 else [df_d for _, df_d in df.groupby(d, observed=True)]

            log_like = 0
            for df_d in groups:
                df_c1c2 = df_d.loc[:, [c1] + c2]
                log_like += np.sum(self._log_density(x=df_c1c2, reference=df_c1c2))
                if len(c2) > 0:
                    df_c2 = df_d.loc[:, c2]
                    log_like -= np.sum(self._log_density(x=df_c2, reference=df_c2))
            return log_like

        else:
            d1 = variable
            c, d2 = split_by_type(parents, self.dtypes)
            groups = [df] if len(d2) == 0 else [df_d2 for _, df_d2 in df.groupby(d2, observed=True)]

            log_like = 0
            for df_d2 in groups:
                n_observed = df_d2[d1].count()
                for _, df_d1d2 in df_d2.groupby([d1], observed=True):
                    log_like += df_d1d2.shape[0] * np.log(df_d1d2.shape[0] / n_observed)
                    if len(c) > 0:
                        df_c = df_d1d2.loc[:, c]
                        log_like += np.sum(self._log_density(x=df_c, reference=df_c))
                        log_like -= np.sum(self._log_density(x=df_c, reference=df_d2.loc[:, c]))
            return log_like

    def _local_score(self, variable: Hashable, parents: tuple[Hashable, ...]) -> float:
        ll = self._log_likelihood(variable=variable, parents=parents)
        return ll
