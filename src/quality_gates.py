
import math


def check_quality_gates(metrics, baseline, config):

    rules = config["evaluation"]

    thresholds = {
        "roc_auc": (
            rules["min_roc_auc"],
            0.0
        ),
        "recall": (
            rules["min_recall"],
            rules.get("recall_tolerance", 0.0)
        ),
        "precision": (
            rules["min_precision"],
            0.0
        ),
        "average_precision": (
            rules["min_average_precision"],
            0.0
        )
    }

    checks = []

    def add_check(metric, actual, target, tolerance):

        actual = float(actual)
        target = float(target)
        tolerance = float(tolerance)

        if not (
            math.isfinite(target)
            and math.isfinite(tolerance)
            and 0 <= tolerance <= target <= 1
        ):
            raise ValueError(
                f"Invalid quality gate: {metric}"
            )

        minimum = target - tolerance

        passed = (
            math.isfinite(actual)
            and actual >= minimum
        )

        checks.append({
            "metric": metric,
            "actual": actual,
            "target": target,
            "tolerance": tolerance,
            "minimum": minimum,
            "target_met": (
                math.isfinite(actual)
                and actual >= target
            ),
            "passed": passed
        })

    for metric, (target, tolerance) in thresholds.items():

        add_check(
            metric,
            metrics[metric],
            target,
            tolerance
        )

    if rules.get("require_baseline_match", False):

        add_check(
            "baseline_average_precision",
            metrics["average_precision"],
            baseline["average_precision"],
            rules.get("baseline_ap_tolerance", 0.0)
        )

    passed = all(
        check["passed"]
        for check in checks
    )

    targets_met = all(
        check["target_met"]
        for check in checks
    )

    return {
        "status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "all_targets_met": targets_met,
        "accepted_with_tolerance": (
            passed and not targets_met
        ),
        "checks": checks
    }
    
