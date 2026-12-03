
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_dataset():

    rng = np.random.default_rng(42)

    n = 200

    epss = rng.uniform(0, 1, n)

    df = pd.DataFrame({
        "cve": [
            f"CVE-2026-{1000 + i}"
            for i in range(n)
        ],
        "epss": epss,
        "percentile": epss,
        "is_kev": (epss >= 0.80).astype(int)
    })

    return df


@pytest.fixture
def sample_config():

    return {
        "data": {
            "features": ["epss", "percentile"],
            "target": "is_kev",
            "test_size": 0.20,
            "validation_size": 0.20,
            "random_state": 42,
            "validation": {
                "min_rows": 100,
                "min_positive_rate": 0.01,
                "max_positive_rate": 0.50,
                "allow_nulls": False,
                "allow_duplicate_cves": False
            }
        },
        "model": {
            "algorithm": "LogisticRegression",
            "parameters": {
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": 42
            },
            "threshold": 0.50
        },
        "evaluation": {
            "min_roc_auc": 0.90,
            "min_recall": 0.80,
            "min_precision": 0.04,
            "min_average_precision": 0.25,
            "require_baseline_match": True,
            "recall_tolerance": 0.005,
            "baseline_ap_tolerance": 0.005,
            "top_k": [10, 20]
        }
    }
    
