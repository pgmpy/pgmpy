import numpy as np
import pandas as pd
import pytest

from pgmpy.base import DAG
from pgmpy.benchmarking._base import _resolve_dataset
from pgmpy.datasets._base import Dataset
from pgmpy.datasets.anm import AdditiveNoiseModel


class TestBenchmarkDatasetResolution:
    def test_resolve_dataset(self):
        registered = [
            ("sachs_discrete", 100, (100, 11), 11, 20),
            ("linear_gaussian", 200, (200, 5), 5, 6),
            ("lead", 1000, (1000, 7), None, None),
        ]
        for name, n_samples, expected_shape, n_nodes, n_edges in registered:
            ds = _resolve_dataset(name, n_samples=n_samples, rng=42)
            assert ds.name == name
            assert ds.data.shape == expected_shape
            assert ds.tags["n_samples"] == expected_shape[0]
            assert ds.tags["n_variables"] == expected_shape[1]
            if n_nodes is not None:
                assert len(ds.ground_truth.nodes()) == n_nodes
                assert len(ds.ground_truth.edges()) == n_edges
            else:
                assert ds.ground_truth is None
            ds2 = _resolve_dataset(name, n_samples=n_samples, rng=42)
            assert np.array_equal(ds.data.values, ds2.data.values)

        tubingen_ds = _resolve_dataset("tubingen/1", n_samples=None, rng=42)
        assert tubingen_ds.name == "tubingen/1"
        assert tubingen_ds.data.shape == (349, 2)
        assert list(tubingen_ds.data.columns) == ["x", "y"]
        assert tubingen_ds.data.iloc[0, 0] == 205.0 and tubingen_ds.data.iloc[0, 1] == 9.7
        assert tubingen_ds.data.iloc[-1, 0] == 615.0 and tubingen_ds.data.iloc[-1, 1] == 6.2
        assert set(tubingen_ds.ground_truth.nodes()) == {"x", "y"}
        assert set(tubingen_ds.ground_truth.edges()) == {("x", "y")}

        sim = AdditiveNoiseModel(n_nodes=8, rng=1)
        ds_sim = _resolve_dataset(sim, n_samples=50, rng=999)
        assert ds_sim.name == "AdditiveNoiseModel(n_nodes=8, rng=1)"
        assert ds_sim.data.shape == (50, 8)
        assert set(ds_sim.ground_truth.nodes()) == {f"X_{i}" for i in range(8)}
        assert set(ds_sim.ground_truth.edges()) == {
            ("X_1", "X_2"),
            ("X_1", "X_3"),
            ("X_1", "X_6"),
            ("X_2", "X_3"),
            ("X_3", "X_6"),
            ("X_4", "X_5"),
            ("X_4", "X_7"),
            ("X_5", "X_0"),
            ("X_5", "X_2"),
            ("X_5", "X_3"),
            ("X_5", "X_6"),
            ("X_7", "X_0"),
            ("X_7", "X_2"),
            ("X_7", "X_3"),
        }
        assert ds_sim.tags["n_samples"] == 50
        assert ds_sim.tags["n_variables"] == 8
        assert np.array_equal(ds_sim.data.values, sim.load_dataframe(n_samples=50).values)

        sim_multi = AdditiveNoiseModel(
            function_type=(np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh, np.exp, np.arctan)
        )
        assert "\n" in repr(sim_multi)
        assert _resolve_dataset(sim_multi, n_samples=10).name == (
            "AdditiveNoiseModel(function_type=(<ufunc 'sin'>, <ufunc 'cos'>, <ufunc 'tan'>, "
            "<ufunc 'sinh'>, <ufunc 'cosh'>, <ufunc 'tanh'>, <ufunc 'exp'>, <ufunc 'arctan'>))"
        )

        df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        ds_obj = Dataset(name="mine", data=df)
        resolved_ds = _resolve_dataset(ds_obj, n_samples=2, rng=42)
        assert resolved_ds is ds_obj
        assert resolved_ds.name == "mine"
        assert resolved_ds.data.shape == (3, 2)

        resolved_df0 = _resolve_dataset(df, n_samples=2, dataset_idx=0, rng=42)
        assert resolved_df0.data is df
        assert resolved_df0.name == "DataFrame_0(3x2)"
        assert resolved_df0.data.shape == (3, 2)
        assert resolved_df0.ground_truth is None
        assert _resolve_dataset(df.copy(), n_samples=2, dataset_idx=1).name == "DataFrame_1(3x2)"

        gt = DAG([("a", "b")])
        ds_nogt = Dataset(name="no_gt", data=pd.DataFrame({"a": [1], "b": [2]}))
        resolved_gt = _resolve_dataset(ds_nogt, ground_truth={"no_gt": gt})
        assert resolved_gt.ground_truth is gt
        assert resolved_gt.tags["has_ground_truth"] is True
        assert ds_nogt.ground_truth is None
        assert ds_nogt.tags is None

        df_gt = pd.DataFrame({"a": [1], "b": [2]})
        assert _resolve_dataset(df_gt, dataset_idx=0, ground_truth={"DataFrame_0(1x2)": gt}).ground_truth is gt

        lead_gt = _resolve_dataset("lead", n_samples=100, ground_truth={"lead": gt}, rng=42)
        assert lead_gt.ground_truth is gt
        assert lead_gt.tags["has_ground_truth"] is True
        assert lead_gt.tags["n_samples"] == 100

        sim_5 = AdditiveNoiseModel(n_nodes=5, rng=1)
        assert (
            _resolve_dataset(sim_5, n_samples=50, ground_truth={"AdditiveNoiseModel(rng=1)": gt}).ground_truth is not gt
        )

        assert _resolve_dataset(ds_nogt, ground_truth={"other_key": gt}).ground_truth is None

        with pytest.warns(UserWarning, match="Requested"):
            ds_excess = _resolve_dataset("sachs_discrete", n_samples=999999, rng=42)
        assert ds_excess.name == "sachs_discrete"
        assert ds_excess.data.shape[0] == 5400
        assert ds_excess.tags["n_samples"] == 5400

        with pytest.raises(ValueError, match="not found"):
            _resolve_dataset("no_such_dataset", n_samples=100, rng=42)

        for bad_input, received in [
            (42, "int"),
            ([1, 2], "list"),
            (AdditiveNoiseModel, "the class AdditiveNoiseModel"),
        ]:
            with pytest.raises(TypeError, match=f"got {received}"):
                _resolve_dataset(bad_input)
