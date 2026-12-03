
import pytest

from src.quality_gates import check_quality_gates


@pytest.fixture
def good_metrics():

    return {
        "roc_auc": 0.96,
        "recall": 0.85,
        "precision": 0.06,
        "average_precision": 0.36
    }


@pytest.fixture
def baseline():

    return {
        "average_precision": 0.349591
    }


def test_all_targets_met(
    good_metrics,
    baseline,
    sample_config
):

    result = check_quality_gates(
        good_metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is True

    assert result["all_targets_met"] is True

    assert (
        result["accepted_with_tolerance"]
        is False
    )


def test_original_model_rejected(
    baseline,
    sample_config
):

    metrics = {
        "roc_auc": 0.659393,
        "recall": 0.232295,
        "precision": 0.171908,
        "average_precision": 0.093251
    }

    result = check_quality_gates(
        metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is False

    assert result["status"] == "FAILED"


def test_logistic_regression_with_tolerance(
    baseline,
    sample_config
):

    metrics = {
        "roc_auc": 0.954081,
        "recall": 0.796034,
        "precision": 0.055195,
        "average_precision": 0.348301
    }

    result = check_quality_gates(
        metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is True

    assert result["all_targets_met"] is False

    assert (
        result["accepted_with_tolerance"]
        is True
    )


def test_recall_below_tolerance(
    good_metrics,
    baseline,
    sample_config
):

    good_metrics["recall"] = 0.794

    result = check_quality_gates(
        good_metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is False


def test_baseline_below_tolerance(
    good_metrics,
    baseline,
    sample_config
):

    good_metrics["average_precision"] = 0.340

    result = check_quality_gates(
        good_metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is False


def test_nan_metric(
    good_metrics,
    baseline,
    sample_config
):

    good_metrics["roc_auc"] = float("nan")

    result = check_quality_gates(
        good_metrics,
        baseline,
        sample_config
    )

    assert result["passed"] is False


def test_invalid_tolerance(
    good_metrics,
    baseline,
    sample_config
):

    sample_config["evaluation"][
        "recall_tolerance"
    ] = -0.10

    with pytest.raises(ValueError):

        check_quality_gates(
            good_metrics,
            baseline,
            sample_config
        )
        
