
import copy

import joblib
import numpy as np
import pytest

from src.data_validation import validate_dataset

from src.train import (
    prepare_data,
    train_model,
    select_threshold
)

from src.evaluate import (
    evaluate_model,
    evaluate_baseline
)

from src.quality_gates import check_quality_gates


@pytest.mark.integration
def test_training_workflow(
    sample_dataset,
    sample_config,
    tmp_path
):

    validation = validate_dataset(
        sample_dataset,
        sample_config["data"]["validation"]
    )

    assert validation["status"] == "PASSED"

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

    model, _ = train_model(
        X_train,
        y_train,
        sample_config
    )

    threshold = select_threshold(
        model,
        X_val,
        y_val,
        sample_config
    )

    assert threshold["status"] == "PASSED"

    effective_config = copy.deepcopy(
        sample_config
    )

    effective_config["model"]["threshold"] = (
        threshold["threshold"]
    )

    metrics = evaluate_model(
        model,
        X_test,
        y_test,
        effective_config
    )

    baseline = evaluate_baseline(
        X_test,
        y_test,
        effective_config
    )

    quality = check_quality_gates(
        metrics,
        baseline,
        effective_config
    )

    assert quality["passed"] is True

    model_path = tmp_path / "model.joblib"

    joblib.dump(
        model,
        model_path
    )

    assert model_path.exists()

    restored_model = joblib.load(
        model_path
    )

    np.testing.assert_allclose(
        model.predict_proba(X_test),
        restored_model.predict_proba(X_test)
    )
    
