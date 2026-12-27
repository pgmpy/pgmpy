import numpy as np
import pandas as pd

from pgmpy.datasets._base import BaseDataset
from pgmpy.utils._warnings import _warn_external


class CausalRiversFlood(BaseDataset):
    """
    References
    ----------
    - :footcite:t:`stein_2025`
    """

    _tags = {
        "name": "causal_rivers_flood",
        "n_variables": 42,
        "n_samples": 3010,
        "has_ground_truth": True,
        "has_expert_knowledge": False,
        "has_missing_data": True,
        "has_index_col": True,
        "is_simulated": False,
        "is_interventional": False,
        "is_discrete": False,
        "is_continuous": True,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = "real/causal-rivers"

    data_url = "data/causal_rivers_flood.csv"
    ground_truth_url = "ground.truth/causal_rivers_flood.graph.txt"
    expert_knowledge_url = None

    missing_values_marker = ""
    sep = ","

    categorical_variables = []
    ordinal_variables = dict()

    @classmethod
    def load_dataframe(
        cls,
        n_samples: int | None = None,
        *,
        rng: int | np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """
        Fetches/reads from cache the CausalRivers Flood time series with a DatetimeIndex.

        Parameters
        ----------
        n_samples : int, optional
            If provided, return a chronologically sorted random subsample of this size.
            Capped at the dataset size.
        rng : int, numpy.random.Generator, or None, default None
            Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
            operating system, so results are not reproducible.

        Returns
        -------
        pandas.DataFrame
            The 42 river sensor time-series columns indexed by ``datetime``.
        """
        # 1: Reads the raw table and parse the datetime column as a DatetimeIndex.
        df = cls._read_table(usecols=None)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")

        # 2: Returns all rows if no subsampling is requested, or warn if n_samples exceeds dataset size.
        if n_samples is None:
            return df

        if n_samples > len(df):
            _warn_external(
                f"Requested {n_samples} samples but dataset only has {len(df)}. Returning all {len(df)} rows.",
                UserWarning,
            )
            return df

        # 3: Samples rows reproducibly while preserving and sorting the DatetimeIndex chronologically.
        return df.sample(n=n_samples, random_state=np.random.default_rng(rng)).sort_index()
