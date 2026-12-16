from pgmpy.datasets._base import BaseDataset


class TCGA(BaseDataset):
    """
    Gene expression (RNA-Seq) measurements for 801 tumour samples from five cancer types in The Cancer Genome Atlas
    Pan-Cancer study. ``cohort`` identifies the cancer type; the remaining columns are the 20,531 gene expression
    levels, already normalised and log-transformed.

    References
    ----------
    - :footcite:t:`weinstein_2013`
    - :footcite:t:`uci_tcga_pancan`
    """

    _tags = {
        "name": "tcga",
        "n_variables": 20532,
        "n_samples": 801,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": False,
        "is_interventional": False,
        "is_discrete": False,
        "is_continuous": False,
        "is_mixed": True,
        "is_ordinal": False,
    }

    base_url = "real/tcga"

    data_url = "data/tcga_pancan_hiseq.csv.gz"
    ground_truth_url = None
    expert_knowledge_url = None

    sep = ","
    compression = "gzip"
    categorical_variables = ["cohort"]
    ordinal_variables = dict()
