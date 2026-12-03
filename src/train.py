
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import precision_recall_curve


def prepare_data(df, config):

    data_config = config["data"]

    X = df[data_config["features"]]
    y = df[data_config["target"]]

    test_size = data_config["test_size"]
    validation_size = data_config["validation_size"]
    random_state = data_config["random_state"]

    if not (
        0 < test_size < 1
        and 0 < validation_size < 1
        and test_size + validation_size < 1
    ):
        raise ValueError("Invalid dataset split sizes")

    X_development, X_test, y_development, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
    )

    relative_validation_size = (
        validation_size / (1 - test_size)
    )

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_development,
            y_development,
            test_size=relative_validation_size,
            random_state=random_state,
            stratify=y_development
        )
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


def train_model(X_train, y_train, config):

    algorithm = config["model"]["algorithm"]
    parameters = config["model"]["parameters"]

    supported_models = {
        "LogisticRegression": LogisticRegression,
        "ExtraTreesClassifier": ExtraTreesClassifier
    }

    if algorithm not in supported_models:
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    model = supported_models[algorithm](
        **parameters
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    return model, elapsed


def select_threshold(model, X_val, y_val, config):

    scores = model.predict_proba(X_val)[:, 1]

    precisions, recalls, thresholds = (
        precision_recall_curve(y_val, scores)
    )

    results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precisions[:-1],
        "recall": recalls[:-1]
    })

    rules = config["evaluation"]

    valid = results[
        (results["recall"] >= rules["min_recall"])
        &
        (results["precision"] >= rules["min_precision"])
    ]

    valid = valid.sort_values(
        by=["precision", "recall", "threshold"],
        ascending=False
    )

    if valid.empty:

        return {
            "status": "NO_VALID_THRESHOLD",
            "threshold": None,
            "validation_precision": None,
            "validation_recall": None
        }

    selected = valid.iloc[0]

    return {
        "status": "PASSED",
        "threshold": float(selected["threshold"]),
        "validation_precision": float(
            selected["precision"]
        ),
        "validation_recall": float(
            selected["recall"]
        )
    }
    
