
import math


def check_quality_gates(
    metrics,
    baseline,
    config
):

    rules = config["evaluation"]

    thresholds = {
        "roc_auc": rules["min_roc_auc"],
        "recall": rules["min_recall"],
        "precision": rules["min_precision"],
        "average_precision":
            rules["min_average_precision"]
    }

    checks = []

    for metric, minimum in thresholds.items():

        actual = float(metrics[metric])

        passed = (
            math.isfinite(actual)
            and actual >= minimum
        )

        checks.append({
            "metric": metric,
            "actual": actual,
            "minimum": minimum,
            "passed": passed
        })

    if rules.get(
        "require_baseline_match",
        False
    ):

        actual = metrics["average_precision"]
        minimum = baseline["average_precision"]

        checks.append({
            "metric": "baseline_average_precision",
            "actual": actual,
            "minimum": minimum,
            "passed": (
                math.isfinite(actual)
                and math.isfinite(minimum)
                and actual >= minimum
            )
        })

    passed = all(
        check["passed"]
        for check in checks
    )

    return {
        "status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "checks": checks
    }
    
