import io

import pandas as pd

from pgmpy.datasets._base import BaseDataset

BASE_URL = "real/coat"

USER_FEATURES_URL = "data/user_features.ascii"
USER_FEATURES_MAP_URL = "data/user_features_map.txt"
ITEM_FEATURES_URL = "data/item_features.ascii"
ITEM_FEATURES_MAP_URL = "data/item_features_map.txt"

DATA_COLUMNS = [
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


def _parse_feature_map(raw_map: bytes) -> tuple[list[str], list[tuple[str, int, int]]]:
    # Step 1: Split the map lines into labels and their category blocks.
    lines = raw_map.decode("utf-8").strip().splitlines()
    labels = [line.split(":", 1)[1] for line in lines]
    # Step 2: Group consecutive lines that belong to the same category into one block.
    blocks = []
    start = 0
    current = lines[0].split(":", 1)[0]
    for index, line in enumerate(lines):
        category = line.split(":", 1)[0]
        if category != current:
            blocks.append((current, start, index))
            start = index
            current = category
    blocks.append((current, start, len(lines)))
    return labels, blocks


def _decode_features(raw_matrix: bytes, raw_map: bytes, prefix: str) -> list[dict]:
    labels, blocks = _parse_feature_map(raw_map)
    matrix = pd.read_csv(io.BytesIO(raw_matrix), sep=r"\s+", header=None).to_numpy()
    # Step 1: Decode each row's one-hot blocks into named labels.
    rows = []
    for row in matrix:
        decoded = {}
        for category, start, end in blocks:
            decoded[f"{prefix}_{category}"] = labels[start:end][int(row[start:end].argmax())]
        rows.append(decoded)
    return rows


def _load_coat_dataframe(dataset_class) -> pd.DataFrame:
    # Step 1: Load the ratings matrix; 0 marks an unrated user-item pair.
    ratings = pd.read_csv(
        io.BytesIO(dataset_class._get_raw_data(dataset_class.data_url)), sep=r"\s+", header=None
    ).to_numpy()
    # Step 2: Decode the user and item feature matrices into named labels.
    users = _decode_features(
        dataset_class._get_raw_data(USER_FEATURES_URL),
        dataset_class._get_raw_data(USER_FEATURES_MAP_URL),
        prefix="user",
    )
    items = _decode_features(
        dataset_class._get_raw_data(ITEM_FEATURES_URL),
        dataset_class._get_raw_data(ITEM_FEATURES_MAP_URL),
        prefix="item",
    )
    # Step 3: Collect one row per rated user-item pair.
    rows = []
    for user, item in zip(*ratings.nonzero()):
        rows.append({**users[user], **items[item], "rating": int(ratings[user, item])})
    df = pd.DataFrame(rows, columns=DATA_COLUMNS)

    for col in dataset_class.categorical_variables:
        df[col] = df[col].astype("category")
    for col, order in dataset_class.ordinal_variables.items():
        df[col] = df[col].astype(pd.CategoricalDtype(categories=order, ordered=True))

    return df


class CoatSelfSelected(BaseDataset):
    """
    Coat shopping data with self-selected exposure: each row is one (user, item) pair rated
    on a 1-5 scale by the user after choosing which jackets to look at themselves. Because
    the users selected the items they rated, the exposure is missing-not-at-random (MNAR),
    which makes this variant the biased observational sample of the Coat study. The eight
    feature columns describe the user and the jacket; ``rating`` is the outcome.

    References
    ----------
    - :footcite:t:`schnabel_2016`
    """

    _tags = {
        "name": "coat_self_selected",
        "n_variables": 9,
        "n_samples": 6960,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": False,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": True,
    }

    base_url = BASE_URL

    data_url = "data/train.ascii"
    ground_truth_url = None
    expert_knowledge_url = None

    categorical_variables = DATA_COLUMNS[:-1]
    ordinal_variables = {"rating": [1, 2, 3, 4, 5]}

    @classmethod
    def load_dataframe(cls, n_samples=None, *, rng=None) -> pd.DataFrame:
        """
        Fetches and decodes the Coat self-selected ratings as a table with one row per rated
        (user, item) pair.

        Parameters
        ----------
        n_samples : int, optional
            If provided, return a random subsample of this size. Capped at the dataset size.
        rng : int, numpy.random.Generator, or None, default None
            Source of randomness, passed to ``numpy.random.default_rng``.

        Returns
        -------
        pandas.DataFrame
            The data columns of the dataset.
        """
        return cls._subsample(_load_coat_dataframe(cls), n_samples=n_samples, rng=rng)


class CoatRandomized(BaseDataset):
    """
    Coat shopping data with randomized exposure: each row is one (user, item) pair where the
    item was assigned to the user uniformly at random before rating, on the same 1-5 scale
    and with the same columns as the self-selected variant. The random assignment removes the
    self-selection bias, so this variant serves as the unbiased sample of the Coat study.

    References
    ----------
    - :footcite:t:`schnabel_2016`
    """

    _tags = {
        "name": "coat_randomized",
        "n_variables": 9,
        "n_samples": 4640,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": False,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": True,
    }

    base_url = BASE_URL

    data_url = "data/test.ascii"
    ground_truth_url = None
    expert_knowledge_url = None

    categorical_variables = DATA_COLUMNS[:-1]
    ordinal_variables = {"rating": [1, 2, 3, 4, 5]}

    @classmethod
    def load_dataframe(cls, n_samples=None, *, rng=None) -> pd.DataFrame:
        """
        Fetches and decodes the Coat randomized ratings as a table with one row per rated
        (user, item) pair.

        Parameters
        ----------
        n_samples : int, optional
            If provided, return a random subsample of this size. Capped at the dataset size.
        rng : int, numpy.random.Generator, or None, default None
            Source of randomness, passed to ``numpy.random.default_rng``.

        Returns
        -------
        pandas.DataFrame
            The data columns of the dataset.
        """
        return cls._subsample(_load_coat_dataframe(cls), n_samples=n_samples, rng=rng)
