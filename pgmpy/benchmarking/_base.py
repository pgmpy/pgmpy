from __future__ import annotations

from dataclasses import replace
from numbers import Integral

import numpy as np
import pandas as pd

from pgmpy.base import ADMG, DAG, MAG, PDAG
from pgmpy.datasets import load_dataset
from pgmpy.datasets._base import BaseSimulatedDataset, Dataset


def _resolve_dataset(
    dataset: str | BaseSimulatedDataset | Dataset | pd.DataFrame,
    n_samples: int | None = None,
    dataset_idx: int = 0,
    ground_truth: dict[str, DAG | PDAG | ADMG | MAG] | None = None,
    *,
    rng: int | np.random.Generator | None = None,
) -> Dataset:
    """
    Resolve one benchmark dataset input into a ``Dataset`` with its label stored in ``name``.

    Parameters
    ----------
    dataset : str, BaseSimulatedDataset, Dataset, or pd.DataFrame
        A registered dataset name, an initialized simulator, or caller-prepared data. ``Dataset`` and
        ``pd.DataFrame`` inputs are used as they are; ``n_samples`` doesn't resample them.

    n_samples : int or None, default=None
        Number of samples to load or simulate.

    dataset_idx : int, default=0
        Zero-based position of ``dataset`` in the benchmark input list, used to distinguish DataFrame labels.

    ground_truth : dict or None, default=None
        Ground-truth graphs keyed by dataset label (``resolved.name``), used only when the resolved dataset has none.

    rng : int, numpy.random.Generator, or None, default=None
        Randomness source forwarded to ``load_dataset`` for registered datasets. Initialized simulators keep their own
        configuration.

    Returns
    -------
    Dataset
        The resolved dataset. The caller's ``Dataset`` or ``pd.DataFrame`` is never modified.

    Raises
    ------
    TypeError
        If ``dataset`` is not a str, BaseSimulatedDataset, Dataset, or pd.DataFrame.

    ValueError
        If ``dataset`` is a name that isn't registered.
    """
    if isinstance(dataset, str):
        resolved = load_dataset(dataset, n_samples=n_samples, rng=rng)
        resolved.tags["n_samples"], resolved.tags["n_variables"] = resolved.data.shape
    elif isinstance(dataset, BaseSimulatedDataset):
        tags = dataset.get_tags()
        df = dataset.load_dataframe(n_samples=n_samples)
        tags["n_samples"], tags["n_variables"] = df.shape
        label = " ".join(repr(dataset).split())
        resolved = Dataset(name=label, data=df, ground_truth=dataset.load_ground_truth(), tags=tags)
    elif isinstance(dataset, Dataset):
        resolved = dataset
    elif isinstance(dataset, pd.DataFrame):
        label = f"DataFrame_{dataset_idx}({dataset.shape[0]}x{dataset.shape[1]})"
        resolved = Dataset(name=label, data=dataset)
    else:
        received = f"the class {dataset.__name__}" if isinstance(dataset, type) else type(dataset).__name__
        raise TypeError(f"dataset must be a str, BaseSimulatedDataset, Dataset, or pd.DataFrame, got {received}.")

    if resolved.ground_truth is None and ground_truth is not None and resolved.name in ground_truth:
        new_tags = dict(resolved.tags) if resolved.tags is not None else {}
        new_tags["has_ground_truth"] = True
        resolved = replace(resolved, ground_truth=ground_truth[resolved.name], tags=new_tags)

    return resolved


def _generate_seeds(
    n_cells: int,
    n_estimators: int,
    *,
    rng: int | np.random.Generator | None = None,
) -> list[tuple[int, list[int]]]:
    """
    Generate independent data and estimator seed schedules for benchmark cells.

    Parameters
    ----------
    n_cells : int
        Non-negative number of data cells in the benchmark grid.

    n_estimators : int
        Non-negative number of estimators evaluated per cell.

    rng : int, numpy.random.Generator, or None, default=None
        Source of randomness, passed to ``numpy.random.default_rng``. If None, fresh entropy is drawn from the
        operating system, so results are not reproducible. Repeating an integer ``rng`` or passing ``Generator``
        instances with the same ``bit_generator.state`` produces identical schedules; calling ``_generate_seeds``
        draws from a supplied ``Generator`` and advances its ``bit_generator.state`` (so restoring
        ``bit_generator.state`` replays the schedule).

    Returns
    -------
    list[tuple[int, list[int]]]
        One ``(data_seed, estimator_seeds)`` entry per cell, where ``data_seed`` and each element of
        ``estimator_seeds`` (ordered by estimator position) are nonnegative 63-bit Python ``int`` values in
        ``[0, 2**63)``.

    Raises
    ------
    TypeError
        If ``n_cells`` or ``n_estimators`` is not an integer (excluding ``bool``), or if ``rng`` has an
        unsupported type.

    ValueError
        If ``n_cells`` or ``n_estimators`` is negative, or if ``rng`` is a negative integer.
    """
    for name, value in (("n_cells", n_cells), ("n_estimators", n_estimators)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}.")

    root_rng = np.random.default_rng(rng)
    entropy = root_rng.integers(0, 2**32, size=4, dtype=np.uint32)
    data_rng, est_rng = np.random.default_rng(entropy).spawn(2)
    data_seeds = data_rng.integers(0, 2**63, size=n_cells, dtype=np.int64).tolist()
    est_seeds = est_rng.integers(0, 2**63, size=(n_cells, n_estimators), dtype=np.int64).tolist()
    return list(zip(data_seeds, est_seeds))
