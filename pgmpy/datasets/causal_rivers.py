from pgmpy.datasets._base import BaseDataset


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
