from pgmpy.datasets._base import BaseDataset


class ArabidopsisIsoprenoid(BaseDataset):
    """
    References
    ----------
    - :footcite:t:`wille_2004`
    """

    _tags = {
        "name": "arabidopsis_isoprenoid",
        "n_variables": 39,
        "n_samples": 118,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": False,
        "is_discrete": False,
        "is_continuous": True,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = "real/arabidopsis-isoprenoid"

    data_url = "data/arabidopsis-isoprenoid.continuous.txt"

    categorical_variables = []

    ordinal_variables = dict()
