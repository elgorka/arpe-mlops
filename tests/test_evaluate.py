
import pytest

from src.evaluate import (
    ranking_metrics,
    evaluate_baseline
)


def test_perfect_ranking():

    y = [1, 1, 0, 0]

    scores = [0.9, 0.8, 0.2, 0.1]

    result = ranking_metrics(
        y,
        scores,
        2
    )

    assert result["positives_found"] == 2

    assert result["precision_at_k"] == 1.0

    assert result["recall_at_k"] == 1.0


def test_imperfect_ranking():

    y = [1, 0, 1, 0]

    scores = [0.9, 0.8, 0.7, 0.6]

    result = ranking_metrics(
        y,
        scores,
        2
    )

    assert result["positives_found"] == 1

    assert result["precision_at_k"] == 0.5

    assert result["recall_at_k"] == 0.5

    assert result["lift_at_k"] == pytest.approx(
        1.0
    )


def test_k_larger_than_dataset():

    result = ranking_metrics(
        [1, 0],
        [0.9, 0.1],
        100
    )

    assert result["k"] == 2

    assert result["recall_at_k"] == 1.0


def test_epss_baseline(
    sample_dataset,
    sample_config
):

    X = sample_dataset[["epss", "percentile"]]
    y = sample_dataset["is_kev"]

    metrics = evaluate_baseline(
        X,
        y,
        sample_config
    )

    assert metrics["roc_auc"] == pytest.approx(
        1.0
    )

    assert metrics["average_precision"] == (
        pytest.approx(1.0)
    )
    
