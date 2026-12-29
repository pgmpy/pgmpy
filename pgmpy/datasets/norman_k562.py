from pgmpy.datasets._base import BaseDataset


class NormanK562(BaseDataset):
    """
    Single-cell expression of K562 cells after CRISPR activation of one or two genes.

    Each variable is the normalized, log-transformed expression of a targeted gene. The ``intervention`` column gives
    the activated gene (``"KLF1"``), the activated pair joined by an underscore (``"CEBPE_RUNX1T1"``), or ``"control"``.

    References
    ----------
    - :footcite:t:`norman_2019`
    - :footcite:t:`peidli_2024`
    """

    _tags = {
        "name": "norman_k562",
        "n_variables": 105,
        "n_samples": 111445,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": True,
        "is_discrete": False,
        "is_continuous": True,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = "real/norman-k562"

    data_url = "data/norman_k562.tsv.gz"
    ground_truth_url = None
    expert_knowledge_url = None

    compression = "gzip"
    intervention_columns = ["intervention"]
    categorical_variables = ["intervention"]
    ordinal_variables = dict()
