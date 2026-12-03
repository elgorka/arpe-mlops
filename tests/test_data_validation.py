
import numpy as np
import pytest

from src.data_validation import (
    validate_dataset,
    DataValidationError
)


def test_valid_dataset(
    sample_dataset,
    sample_config
):

    report = validate_dataset(
        sample_dataset,
        sample_config["data"]["validation"]
    )

    assert report["status"] == "PASSED"


@pytest.mark.parametrize(
    "column,value",
    [
        ("epss", -0.1),
        ("epss", 1.5),
        ("percentile", 2.0),
        ("is_kev", 3),
        ("cve", "INVALID-CVE")
    ]
)
def test_invalid_values(
    sample_dataset,
    sample_config,
    column,
    value
):

    sample_dataset.loc[0, column] = value

    with pytest.raises(DataValidationError):

        validate_dataset(
            sample_dataset,
            sample_config["data"]["validation"]
        )


def test_missing_column(
    sample_dataset,
    sample_config
):

    df = sample_dataset.drop(
        columns=["epss"]
    )

    with pytest.raises(DataValidationError):

        validate_dataset(
            df,
            sample_config["data"]["validation"]
        )


def test_null_values(
    sample_dataset,
    sample_config
):

    sample_dataset.loc[0, "epss"] = np.nan

    with pytest.raises(DataValidationError):

        validate_dataset(
            sample_dataset,
            sample_config["data"]["validation"]
        )


def test_duplicate_cve(
    sample_dataset,
    sample_config
):

    sample_dataset.loc[1, "cve"] = (
        sample_dataset.loc[0, "cve"]
    )

    with pytest.raises(DataValidationError):

        validate_dataset(
            sample_dataset,
            sample_config["data"]["validation"]
        )


def test_single_target_class(
    sample_dataset,
    sample_config
):

    sample_dataset["is_kev"] = 0

    with pytest.raises(DataValidationError):

        validate_dataset(
            sample_dataset,
            sample_config["data"]["validation"]
        )


def test_insufficient_rows(
    sample_dataset,
    sample_config
):

    with pytest.raises(DataValidationError):

        validate_dataset(
            sample_dataset.head(10),
            sample_config["data"]["validation"]
        )
        
