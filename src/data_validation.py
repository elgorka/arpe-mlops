
import pandas as pd
from pandas.api.types import is_numeric_dtype


class DataValidationError(ValueError):
    pass


def validate_dataset(df, rules):

    errors = []

    required_columns = {
        "cve",
        "epss",
        "percentile",
        "is_kev"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise DataValidationError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(df) < rules["min_rows"]:
        errors.append("Insufficient number of rows")

    if not rules["allow_nulls"]:
        if df[list(required_columns)].isnull().any().any():
            errors.append("Null values detected")

    if not rules["allow_duplicate_cves"]:
        if df["cve"].duplicated().any():
            errors.append("Duplicate CVEs detected")

    valid_cves = (
        df["cve"]
        .astype("string")
        .str.fullmatch(r"CVE-\d{4}-\d{4,}", na=False)
    )

    if not valid_cves.all():
        errors.append("Invalid CVE identifiers")

    for column in ["epss", "percentile"]:

        if not is_numeric_dtype(df[column]):
            errors.append(
                f"{column} must be numeric"
            )

        elif not df[column].between(0, 1).all():
            errors.append(
                f"{column} contains out-of-range values"
            )

    valid_target = (
        is_numeric_dtype(df["is_kev"])
        and df["is_kev"].isin([0, 1]).all()
    )

    if not valid_target:
        errors.append("Invalid target values")

    else:

        positive_rate = df["is_kev"].mean()

        if df["is_kev"].nunique() != 2:
            errors.append("Both target classes required")

        if not (
            rules["min_positive_rate"]
            <= positive_rate
            <= rules["max_positive_rate"]
        ):
            errors.append(
                "Unexpected positive class proportion"
            )

    if errors:
        raise DataValidationError(
            "; ".join(errors)
        )

    return {
        "status": "PASSED",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "positives": int(df["is_kev"].sum()),
        "positive_rate": float(df["is_kev"].mean()),
        "duplicate_cves": int(
            df["cve"].duplicated().sum()
        ),
        "null_values": int(
            df[list(required_columns)].isnull().sum().sum()
        )
    }
