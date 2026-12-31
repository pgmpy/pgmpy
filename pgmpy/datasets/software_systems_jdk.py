from pgmpy.datasets._base import BaseDataset


class SoftwareSystemsJDK(BaseDataset):
    """
    References
    ----------
    - :footcite:t:`gentzel_2019`
    """

    _tags = {
        "name": "software_systems_jdk",
        "n_variables": 12,
        "n_samples": 37840,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": True,
        "is_discrete": False,
        "is_continuous": False,
        "is_mixed": True,
        "is_ordinal": False,
    }

    base_url = "real/software-systems-jdk"

    data_url = "data/jdk-results.csv"

    sep = ","

    intervention_columns = [
        "debug",
        "obfuscate",
        "optimize",
        "parallelgc",
    ]

    categorical_variables = [
        "repo_name",
        "debug",
        "obfuscate",
        "optimize",
        "parallelgc",
    ]
    ordinal_variables = dict()
