from __future__ import annotations

import io

import numpy as np
import pandas as pd

from pgmpy.datasets._base import BaseDataset
from pgmpy.utils._warnings import _warn_external


class _CausalTimeDataset(BaseDataset):
    """
    Shared loader for the CausalTime time-series causal discovery benchmark.

    Each subset stores generated observations as ``gen_data.npy`` with shape
    ``(n_series, n_time_steps, 2 * n_variables)``. The first ``n_variables`` channels are the
    observed variables and the remaining channels are the residual terms; only the observed
    channels are exposed through :meth:`load_dataframe`.

    The ground truth is ``graph.npy``, an ``n_variables x n_variables`` binary matrix whose rows
    index the effect and whose columns index the cause. :meth:`load_ground_truth` transposes it to
    pgmpy's ``loc[cause, effect]`` orientation and returns it as a ``pandas.DataFrame``. The matrix
    can contain cycles, reciprocal edges, symmetric edges and self-loops, which pgmpy's graph
    classes do not represent, so it is kept as a matrix instead of being converted to a graph.
    Consequently, pgmpy's graph-based metrics do not accept the ground truth directly.

    The released matrix is the paper's hypothetical causal graph ``H``: the upper-left
    observed-variable block of the full ``2 * n_variables`` actual causal graph. Its diagonal is
    one for every variable because the generator always conditions each variable on its own past
    values, so it represents self-dependence in the lagged graph. For the PM2.5 and traffic
    subsets, ``H`` is built from pairwise geographic distances and is symmetric, so it encodes
    proximity rather than edge orientation. The benchmark evaluates predictions against ``H``.

    The data files are not yet hosted on the Hugging Face Hub. Until redistribution permissions
    are confirmed, loading these datasets from the Hub will fail; the test suite uses local
    fixtures instead.
    """

    _tags = {
        "has_ground_truth": True,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": False,
        "is_discrete": False,
        "is_continuous": True,
        "is_mixed": False,
        "is_ordinal": False,
    }

    data_url = "data/gen_data.npy"
    ground_truth_url = "ground.truth/graph.npy"
    expert_knowledge_url = None

    categorical_variables = []
    ordinal_variables = dict()

    @staticmethod
    def _variable_names(n_variables: int) -> list[str]:
        return [f"x{i}" for i in range(n_variables)]

    @classmethod
    def load_dataframe(
        cls,
        n_samples: int | None = None,
        *,
        rng: int | np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """
        Fetches the observed channels of the generated time series.

        Parameters
        ----------
        n_samples : int, optional
            Number of independent series to return. If None, all series are returned. If greater
            than the number of available series, all series are returned with a warning. Sampled
            series are renumbered ``0`` to ``n_samples - 1`` in the ``instance`` index level.
        rng : int, numpy.random.Generator, or None, default None
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

        Returns
        -------
        pandas.DataFrame
            A long-format DataFrame with a MultiIndex named ``("instance", "time")`` and one column
            per observed variable.
        """
        raw_data = np.load(io.BytesIO(cls._get_raw_data(cls.data_url)))

        n_series, n_time_steps, n_channels = raw_data.shape
        n_variables = n_channels // 2

        if n_samples is not None:
            if n_samples > n_series:
                _warn_external(
                    f"Requested {n_samples} series but dataset only has {n_series}. Returning all {n_series} series.",
                    UserWarning,
                )
            else:
                indices = np.random.default_rng(rng).choice(n_series, size=n_samples, replace=False)
                raw_data = raw_data[np.sort(indices)]
                n_series = raw_data.shape[0]

        observed = raw_data[:, :, :n_variables].reshape(n_series * n_time_steps, n_variables)
        index = pd.MultiIndex.from_product(
            [range(n_series), range(n_time_steps)],
            names=["instance", "time"],
        )
        return pd.DataFrame(observed, index=index, columns=cls._variable_names(n_variables))

    @classmethod
    def load_ground_truth(cls, **kwargs) -> pd.DataFrame | None:
        """
        Fetches the ground-truth adjacency matrix.

        The released matrix has the effect on the row and the cause on the column. It is transposed
        so that ``ground_truth.loc[u, v] == 1`` means ``u -> v``, matching
        ``DAG.to_adjacency(encoding="binary")``. Cycles, reciprocal edges, symmetric edges and the
        diagonal entries of the released matrix are preserved.

        Parameters
        ----------
        **kwargs
            Absorbed for call-signature compatibility with ``load_dataset()``.

        Returns
        -------
        pandas.DataFrame or None
            The binary adjacency matrix, or None if the dataset has no ground truth.
        """
        if not cls.get_class_tag("has_ground_truth"):
            return None

        graph = np.load(io.BytesIO(cls._get_raw_data(cls.ground_truth_url)))
        variable_names = cls._variable_names(graph.shape[0])
        return pd.DataFrame(graph.T.astype(int), index=variable_names, columns=variable_names)


class CausalTimeMedical(_CausalTimeDataset):
    """
    CausalTime benchmark generated from MIMIC-IV vital signs and chart events.

    The raw observation array has shape ``(480, 40, 40)``: 480 series of 40 time steps, with 20
    observed variables and 20 residual channels. The ground truth is a ``20 x 20`` binary matrix.
    This subset is derived from MIMIC-IV and must not be redistributed without permission.

    References
    ----------
    - :footcite:t:`cheng_2024`
    """

    _tags = {
        "name": "causaltime_medical",
        "n_variables": 20,
        "n_samples": 480,
    }

    base_url = "simulated/causaltime/medical"


class CausalTimePM25(_CausalTimeDataset):
    """
    CausalTime benchmark generated from air quality measurements at monitoring stations.

    The raw observation array has shape ``(480, 40, 72)``: 480 series of 40 time steps, with 36
    observed variables and 36 residual channels. The ground truth is a ``36 x 36`` binary matrix.

    References
    ----------
    - :footcite:t:`cheng_2024`
    """

    _tags = {
        "name": "causaltime_pm25",
        "n_variables": 36,
        "n_samples": 480,
    }

    base_url = "simulated/causaltime/pm25"


class CausalTimeTraffic(_CausalTimeDataset):
    """
    CausalTime benchmark generated from traffic sensor measurements.

    The raw observation array has shape ``(480, 40, 40)``: 480 series of 40 time steps, with 20
    observed variables and 20 residual channels. The ground truth is a ``20 x 20`` binary matrix.

    References
    ----------
    - :footcite:t:`cheng_2024`
    """

    _tags = {
        "name": "causaltime_traffic",
        "n_variables": 20,
        "n_samples": 480,
    }

    base_url = "simulated/causaltime/traffic"
