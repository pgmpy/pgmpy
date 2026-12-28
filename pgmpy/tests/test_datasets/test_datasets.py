import pandas as pd
import pytest

from pgmpy.base import DAG
from pgmpy.causal_discovery import ExpertKnowledge
from pgmpy.datasets import list_datasets, load_dataset
from pgmpy.datasets.sachs import SachsMixed

ALL_DATASETS = [
    "abalone_continuous",
    "abalone_mixed",
    "adult",
    "airfoil",
    "angrist_krueger_qob",
    "algerian_forest",
    "apple_watch_fitbit",
    "auto_mpg",
    "blue_driver",
    "boston_housing",
    "causalbench_k562",
    "causalbench_rpe1",
    "cities",
    "coat_randomized",
    "coat_self_selected",
    "college_plans",
    "contraceptive_method",
    "cover_type",
    "credit_approval",
    "cystic_fibrosis",
    "depression_coping",
    "dropouts",
    "dry_bean",
    "galton_stature",
    "goldberg",
    "hitters",
    "htru2",
    "iq_brain_size",
    "lead",
    "myocardial_infarction",
    "pima_diabetes",
    "pittsburgh_bridges",
    "population_threshold_rdd_italy",
    "residential_building",
    "sachs_continuous",
    "sachs_continuous_jittered",
    "sachs_continuous_jittered_logscale",
    "sachs_continuous_logscale",
    "sachs_discrete",
    "sachs_mixed",
    "seoul_bike",
    "south_german_credit",
    "spartina",
    "student_performance",
    "superconductivity",
    "teacher_burnout",
    "uscrime",
    "wine_quality_red",
    "wine_quality_red_white_mixed",
    "wine_quality_white",
    "yacht_hydrodynamics",
]


def test_list_datasets():
    found_datasets = list_datasets()
    for dataset in ALL_DATASETS:
        assert dataset in found_datasets

    assert "abalone_continuous" not in list_datasets(has_ground_truth=True)

    cont_names = list_datasets(is_continuous=True)

    assert "abalone_continuous" in cont_names
    assert "sachs_discrete" not in cont_names
    assert "abalone_mixed" not in cont_names


def test_load_dataset():
    for dataset_name in ["sachs_discrete"]:
        dataset = load_dataset(dataset_name)
        assert dataset.name == dataset_name
        assert dataset.data.shape == (
            dataset.tags["n_samples"],
            dataset.tags["n_variables"],
        )
        assert isinstance(dataset.data, pd.DataFrame)
        assert isinstance(dataset.tags, dict)

        if dataset.tags["has_ground_truth"]:
            assert isinstance(dataset.ground_truth, DAG)
        else:
            assert dataset.ground_truth is None

        if dataset.tags["has_expert_knowledge"]:
            assert isinstance(dataset.expert_knowledge, ExpertKnowledge)
        else:
            assert dataset.expert_knowledge is None

        if dataset.tags["has_missing_data"]:
            assert dataset.data.isna().any().any()

    assert "sachs_mixed" in list_datasets(has_expert_knowledge=True)
    proteins = SachsMixed.load_expert_knowledge().temporal_order[1]
    assert proteins == list(load_dataset("sachs_discrete").data.columns)


def test_load_covariance_dataset():
    for name in ["goldberg", "spartina", "lead", "cities"]:
        dataset = load_dataset(name)
        assert dataset.name == name
        assert dataset.data.shape == (
            dataset.tags["n_samples"],
            dataset.tags["n_variables"],
        )
        assert isinstance(dataset.data, pd.DataFrame)
        assert isinstance(dataset.tags, dict)

    # n_samples controls generated covariance dataset size.
    dataset = load_dataset("goldberg", n_samples=25, rng=42)
    assert dataset.data.shape[0] == 25

    # The same seed produces identical generated data.
    ds1 = load_dataset("goldberg", rng=42)
    ds2 = load_dataset("goldberg", rng=42)
    pd.testing.assert_frame_equal(ds1.data, ds2.data)


def test_load_tubingen_dataset():
    for i in [1, 47, 108]:
        dataset = load_dataset(f"tubingen/{i}")

        assert dataset.name == f"tubingen/{i}"
        assert isinstance(dataset.data, pd.DataFrame)
        assert list(dataset.data.columns) == ["x", "y"]

        assert isinstance(dataset.ground_truth, DAG)

    # Tubingen supports n_samples by subsampling the selected pair.
    expected = load_dataset("tubingen/1")
    dataset = load_dataset("tubingen/1", n_samples=10, rng=42)
    assert dataset.data.shape == (10, expected.data.shape[1])
    assert list(dataset.data.columns) == list(expected.data.columns)
    assert set(dataset.ground_truth.edges()) == set(expected.ground_truth.edges())

    # Simulator-specific kwargs are ignored with a warning.
    with pytest.warns(UserWarning, match="ignore"):
        actual = load_dataset("tubingen/1", edge_prob=0.3)
    pd.testing.assert_frame_equal(actual.data, expected.data)
    assert set(actual.ground_truth.edges()) == set(expected.ground_truth.edges())


def test_tubingen_missing_data_tag():
    for i in [1, 47, 108]:
        dataset = load_dataset(f"tubingen/{i}")
        actual_missing = dataset.data.isnull().any().any()
        assert dataset.tags["has_missing_data"] == actual_missing, (
            f"tubingen/{i}: has_missing_data tag is {dataset.tags['has_missing_data']} "
            f"but actual NaN presence is {actual_missing}"
        )


def test_tubingen_invalid_format():
    with pytest.raises(ValueError):
        load_dataset("tubingen")
    with pytest.raises(ValueError):
        load_dataset("tubingen/")
    with pytest.raises(ValueError):
        load_dataset("tubingen/abc")
    with pytest.raises(ValueError):
        load_dataset("tubingen/999")


def test_population_threshold_rdd_italy_tags():
    from pgmpy.datasets.population_threshold_rdd import PopulationThresholdRDDItaly

    assert "population_threshold_rdd_italy" in list_datasets()
    assert "population_threshold_rdd_italy" in list_datasets(is_mixed=True)
    assert "population_threshold_rdd_italy" not in list_datasets(is_continuous=True)

    tags = PopulationThresholdRDDItaly.get_class_tags()
    assert tags["name"] == "population_threshold_rdd_italy"
    assert tags["n_samples"] == 10409
    assert tags["n_variables"] == 19
    assert tags["has_missing_data"] is True
    assert tags["is_mixed"] is True
    assert tags["has_ground_truth"] is False
    assert tags["is_simulated"] is False
    assert PopulationThresholdRDDItaly.categorical_variables == ["macro_area"]
    assert PopulationThresholdRDDItaly.missing_values_marker == "NA"


def test_coat_tags():
    from pgmpy.datasets.coat import CoatRandomized, CoatSelfSelected

    assert "coat_randomized" in list_datasets()
    assert "coat_self_selected" in list_datasets()
    assert "coat_randomized" not in list_datasets(is_continuous=True)
    assert "coat_self_selected" not in list_datasets(is_continuous=True)
    assert "coat_randomized" not in list_datasets(has_ground_truth=True)
    assert "coat_self_selected" not in list_datasets(has_ground_truth=True)

    for dataset_class, name, n_samples in [
        (CoatSelfSelected, "coat_self_selected", 6960),
        (CoatRandomized, "coat_randomized", 4640),
    ]:
        tags = dataset_class.get_class_tags()
        assert tags["name"] == name
        assert tags["n_samples"] == n_samples
        assert tags["n_variables"] == 9
        assert tags["has_missing_data"] is False
        assert tags["has_ground_truth"] is False
        assert tags["is_simulated"] is False
        assert tags["is_discrete"] is True
        assert tags["is_ordinal"] is True
        assert dataset_class.categorical_variables == [
            "user_gender",
            "user_age",
            "user_location",
            "user_fashioninterest",
            "item_gender",
            "item_jackettype",
            "item_color",
            "item_onfrontpage",
        ]
        assert dataset_class.ordinal_variables == {"rating": [1, 2, 3, 4, 5]}


def test_coat_load():
    expected_columns = [
        "user_gender",
        "user_age",
        "user_location",
        "user_fashioninterest",
        "item_gender",
        "item_jackettype",
        "item_color",
        "item_onfrontpage",
        "rating",
    ]

    dataset = load_dataset("coat_self_selected")
    assert list(dataset.data.columns) == expected_columns
    assert len(dataset.data) == 6
    expected = [
        ["women", "20-30", "urban", "very", "men", "bomber", "black", "yes", 3],
        ["women", "20-30", "urban", "very", "men", "packable", "gray", "no", 4],
        ["men", "30-40", "rural", "moderately", "women", "trench", "navy", "no", 2],
        ["men", "30-40", "rural", "moderately", "women", "rain", "red", "yes", 5],
        ["men", "over 60", "suburban", "not at all", "men", "bomber", "black", "yes", 1],
        ["men", "over 60", "suburban", "not at all", "women", "trench", "navy", "no", 4],
    ]
    actual = dataset.data.astype(object).values.tolist()
    assert actual == expected

    dataset = load_dataset("coat_randomized")
    assert list(dataset.data.columns) == expected_columns
    assert len(dataset.data) == 5
    expected = [
        ["women", "20-30", "urban", "very", "women", "trench", "navy", "no", 4],
        ["women", "20-30", "urban", "very", "women", "rain", "red", "yes", 2],
        ["men", "30-40", "rural", "moderately", "men", "bomber", "black", "yes", 3],
        ["men", "30-40", "rural", "moderately", "men", "packable", "gray", "no", 1],
        ["men", "over 60", "suburban", "not at all", "women", "trench", "navy", "no", 5],
    ]
    actual = dataset.data.astype(object).values.tolist()
    assert actual == expected

    # n_samples subsamples the fixture and a fixed rng is reproducible.
    sub1 = load_dataset("coat_self_selected", n_samples=3, rng=42)
    sub2 = load_dataset("coat_self_selected", n_samples=3, rng=42)
    assert sub1.data.shape == (3, 9)
    pd.testing.assert_frame_equal(sub1.data, sub2.data)
    assert load_dataset("coat_randomized", n_samples=2, rng=7).data.shape == (2, 9)


def test_invalid_input():
    with pytest.raises(ValueError):
        load_dataset("non_existent_dataset")


def test_invalid_tag():
    with pytest.raises(ValueError, match="Unrecognized filter argument"):
        list_datasets(is_paraterized=True)

    with pytest.raises(ValueError, match="Unrecognized filter argument"):
        list_datasets(num_samples=100)


def test_static_dataset_n_samples():
    full = load_dataset("sachs_discrete")

    # n_samples controls the number of returned rows.
    sampled = load_dataset("sachs_discrete", n_samples=100, rng=42)
    assert sampled.data.shape == (100, full.data.shape[1])
    assert list(sampled.data.columns) == list(full.data.columns)

    # Oversized n_samples is capped at the full dataset size and warns.
    with pytest.warns(UserWarning, match="Requested"):
        oversized = load_dataset("sachs_discrete", n_samples=999999)
    assert oversized.data.shape[0] == full.data.shape[0]

    # The same seed gives the same subsample.
    ds1 = load_dataset("sachs_discrete", n_samples=50, rng=42)
    ds2 = load_dataset("sachs_discrete", n_samples=50, rng=42)
    pd.testing.assert_frame_equal(ds1.data, ds2.data)
