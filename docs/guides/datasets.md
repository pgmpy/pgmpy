# Example Datasets

```{eval-rst}
.. meta::
   :description: Find and load the benchmark datasets in pgmpy.
```

pgmpy has a collection of benchmark datasets for causal discovery and graphical models.
Each dataset contains the data table and its metadata, for example the ground-truth graph,
expert knowledge, and tags. pgmpy downloads the data when you load a dataset.

:::{tip}
**When to use this vs. Example Models:** *Example Datasets* contain data tables. Use them
to learn graph structures and parameters. {doc}`Example Models <example_models>` contain
graph structures, and some also contain parameters. Use them for inference, simulation, and
benchmarks.
:::

## At a Glance

::::{grid} 1 1 2 2
:gutter: 3
:class-container: pgmpy-card-grid pgmpy-glance-grid

:::{grid-item-card} Unified API
:link: "#api"
:link-type: url
:class-card: sd-card-hover

Find datasets with `list_datasets(...)` and load them with `load_dataset(...)`.
:::

:::{grid-item-card} Filtering
:link: "#filtering"
:link-type: url
:class-card: sd-card-hover

Filter the datasets by data type, size, and metadata before you load them.
:::

:::{grid-item-card} Bundled Metadata
:link: "#bundled-metadata"
:link-type: url
:class-card: sd-card-hover

Each dataset contains its ground-truth graph, expert knowledge, and tags together with the data.
:::

:::{grid-item-card} Available Datasets
:link: "#available-datasets"
:link-type: url
:class-card: sd-card-hover

A table of all datasets with their size, data type, and metadata.
:::
::::

## API

The dataset API has two functions. One function finds datasets, and the other loads them:

```python
from pgmpy.datasets import list_datasets, load_dataset

matches = list_datasets(is_discrete=True, has_ground_truth=True)
dataset = load_dataset(matches[0])

print(dataset.name)
print(dataset.data.shape)
print(dataset.tags)
```

The loaded object contains the data as a `pandas.DataFrame` and all the metadata of the
dataset.

## Filtering

`list_datasets(**filters)` returns only the datasets that match the filters. You can
filter on:

- data type: `is_discrete`, `is_continuous`, `is_mixed`.
- metadata: `has_ground_truth`, `has_expert_knowledge`.
- size: `n_variables`, `n_samples`.
- data origin: `is_simulated`, `is_interventional`.

## Bundled Metadata

Each loaded dataset has these attributes:

- **`data`**: The data table as a `pandas.DataFrame`. Give it directly to `estimator.fit(data)`.
- **`ground_truth`**: The true causal graph, if the dataset has one. Use it with supervised metrics.
  For time-series benchmarks such as CausalTime, this is a binary adjacency `pandas.DataFrame`
  instead; see [Time-series datasets](#time-series-datasets).
- **`expert_knowledge`**: Domain constraints, if the dataset has them. Use them with discovery
  algorithms.
- **`interventions`**: For interventional datasets, the interventions applied to each row of `data`.
- **`tags`**: A dictionary with the properties of the dataset.

The Sachs datasets with interventions (`sachs_mixed`, `sachs_continuous_jittered`, and
`sachs_continuous_jittered_logscale`) have one indicator column per intervention, and their
`expert_knowledge` places the indicators in a tier before the proteins. Join `interventions` to
`data` before fitting, and remove the indicators from the learned graph before comparing it with
`ground_truth`, which has only the proteins:

```python
import pandas as pd

from pgmpy.causal_discovery import PC
from pgmpy.datasets import load_dataset
from pgmpy.metrics import SHD

dataset = load_dataset("sachs_mixed")
X = pd.concat([dataset.data, dataset.interventions.astype(int)], axis=1)
est = PC(expert_knowledge=dataset.expert_knowledge, return_type="dag").fit(X)

proteins = est.causal_graph_.subgraph(dataset.data.columns).copy()
SHD().evaluate(true_causal_graph=dataset.ground_truth, est_causal_graph=proteins)
```

## Time-series datasets

Some benchmarks contain multiple independent series rather than one flat table. The CausalTime
subsets (`causaltime_medical`, `causaltime_pm25`, `causaltime_traffic`) are returned as a
long-format `pandas.DataFrame` with a two-level index named `instance` and `time`, matching
pgmpy's `pd-multiindex` time-series format:

```python
# Once the CausalTime files are available on the Hub:
dataset = load_dataset("causaltime_medical")
dataset.data.index.names  # ["instance", "time"]
dataset.data.shape        # (480 * 40, 20)
```

Only the observed channels are exposed; the residual channels in the raw `gen_data.npy` files are
not. The `n_samples` tag counts independent series, so `load_dataset(name, n_samples=100)` returns
100 complete series (`100 * 40` rows), renumbered `0` to `99` in the `instance` index level. These
rows are not independent and identically distributed, so pgmpy's static causal discovery estimators
should not be applied to them directly.

`ground_truth` is a binary adjacency `pandas.DataFrame` because the CausalTime matrices can contain
cycles, reciprocal edges, symmetric edges and self-loops, which pgmpy's graph classes do not
represent. It uses pgmpy's orientation: `ground_truth.loc[u, v] == 1` means `u -> v`. The diagonal
entries of the released matrix are preserved, so zero them before further processing. Graph-based
metrics such as `SHD` accept only `DAG` or `PDAG` objects; do not pass this DataFrame to them
directly. The released matrix is the benchmark's hypothetical causal graph `H`, the upper-left
observed-variable block of the full `2N x 2N` graph. Its diagonal is one for every variable because
the generator always conditions each variable on its own past values. For PM2.5 and traffic, `H` is
built from pairwise geographic distances and is symmetric, so it does not orient edges.

The CausalTime data files are not yet hosted on the Hugging Face Hub while redistribution
permissions are being confirmed. The medical subset is derived from MIMIC-IV and must not be
redistributed without permission.

## Available Datasets

This table shows all datasets that `list_datasets()` returns, with the tags that you can
filter on. `tubingen` is a collection of 108 cause-effect pairs. To load one pair, use
`load_dataset("tubingen/<pair_id>")`, with a `<pair_id>` from 1 to 108. A simulated dataset
gives the number of samples that you request.

```{eval-rst}
.. pgmpy-catalog:: datasets
```

## See Also

:::{seealso}
- {doc}`Causal Discovery <causal_discovery>` — Use loaded datasets to learn causal graphs.
- {doc}`Example Models <example_models>` — Graph structures to use with these datasets.
:::

## API Reference

- {doc}`Datasets and Example Models API <../api/data>`
