
import numpy as np
import pytest

from src.train import (
    prepare_data,
    train_model,
    select_threshold
)


def test_dataset_split(
    sample_dataset,
    sample_config
):

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data(
        sample_dataset,
        sample_config
    )

    assert len(X_train) == 120
    assert len(X_val) == 40
    assert len(X_test) == 40

    assert (
        len(X_train)
        + len(X_val)
        + len(X_test)
    ) == len(sample_dataset)

    assert set(X_train.index).isdisjoint(
        X_test.index
    )

    assert set(X_train.index).isdisjoint(
        X_val.index
    )

    assert set(X_val.index).isdisjoint(
        X_test.index
    )


def test_model_training(
    sample_dataset,
    sample_config
):

    X_train, _, X_test, y_train, _, _ = (
        prepare_data(
            sample_dataset,
            sample_config
        )
    )

    model, elapsed = train_model(
        X_train,
        y_train,
        sample_config
    )

    scores = model.predict_proba(
        X_test
    )[:, 1]

    assert len(scores) == len(X_test)

    assert np.all(np.isfinite(scores))

    assert np.all(
        (scores >= 0) & (scores <= 1)
    )

    assert elapsed >= 0


def test_threshold_selection(
    sample_dataset,
    sample_config
):

    X_train, X_val, _, y_train, y_val, _ = (
        prepare_data(
            sample_dataset,
            sample_config
        )
    )

    model, _ = train_model(
        X_train,
        y_train,
        sample_config
    )

    report = select_threshold(
        model,
        X_val,
        y_val,
        sample_config
    )

    assert report["status"] == "PASSED"

    assert 0 <= report["threshold"] <= 1

    assert report["validation_recall"] >= 0.80

    assert report["validation_precision"] >= 0.04


def test_unsupported_algorithm(
    sample_dataset,
    sample_config
):

    sample_config["model"]["algorithm"] = (
        "InvalidAlgorithm"
    )

    X = sample_dataset[["epss", "percentile"]]
    y = sample_dataset["is_kev"]

    with pytest.raises(ValueError):

        train_model(
            X,
            y,
            sample_config
        )


def test_invalid_split(
    sample_dataset,
    sample_config
):

    sample_config["data"]["test_size"] = 0.90

    with pytest.raises(ValueError):

        prepare_data(
            sample_dataset,
            sample_config
        )
        
