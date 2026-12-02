
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def ranking_metrics(y_true, scores, k):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    k = min(k, len(y_true))

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:k]

    positives = int(
        y_true[indices].sum()
    )

    prevalence = y_true.mean()

    precision = positives / k
    recall = positives / y_true.sum()

    lift = (
        precision / prevalence
        if prevalence > 0
        else 0
    )

    return {
        "k": int(k),
        "positives_found": positives,
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
        "lift_at_k": float(lift)
    }


def evaluate_model(model, X_test, y_test, config):

    threshold = config["model"]["threshold"]

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(y_test, predictions)
        ),
        "f1": float(
            f1_score(y_test, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_test,
                probabilities
            )
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }

    metrics["ranking"] = {
        str(k): ranking_metrics(
            y_test,
            probabilities,
            k
        )
        for k in config["evaluation"]["top_k"]
    }

    return metrics


def evaluate_baseline(X_test, y_test, config):

    epss_scores = X_test["epss"].to_numpy()

    return {
        "roc_auc": float(
            roc_auc_score(y_test, epss_scores)
        ),
        "average_precision": float(
            average_precision_score(
                y_test,
                epss_scores
            )
        ),
        "ranking": {
            str(k): ranking_metrics(
                y_test,
                epss_scores,
                k
            )
            for k in config["evaluation"]["top_k"]
        }
    }
