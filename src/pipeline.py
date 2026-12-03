
import argparse
import copy
import hashlib
import json
import logging
import subprocess
import sys
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.data_validation import validate_dataset

from src.data_version import (
    calculate_sha256,
    generate_data_metadata,
    save_metadata
)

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


def run_pipeline(config_file):

    start = time.perf_counter()

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    run_path = Path("artifacts") / run_id

    run_path.mkdir(
        parents=True,
        exist_ok=False
    )

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                run_path / "pipeline.log"
            )
        ],
        force=True
    )

    logger = logging.getLogger("ARPE")

    summary = {
        "run_id": run_id,
        "started_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "RUNNING"
    }

    exit_code = 1

    try:

        # 1. Load configuration

        logger.info("Loading configuration")

        config_file = Path(config_file)

        config = yaml.safe_load(
            config_file.read_text(
                encoding="utf-8"
            )
        )

        summary["config_sha256"] = (
            calculate_sha256(config_file)
        )

        summary["git_commit"] = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True
            ).strip()
        )

        summary["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True
            ).strip()
        )

        save_metadata(
            config,
            run_path / "configuration.json"
        )

        # 2. Load and validate data

        logger.info("Loading dataset")

        data_path = Path(
            config["data"]["path"]
        )

        df = pd.read_csv(data_path)

        validation = validate_dataset(
            df,
            config["data"]["validation"]
        )

        save_metadata(
            validation,
            run_path / "data_validation.json"
        )

        metadata = generate_data_metadata(
            data_path,
            df
        )

        manifest = json.loads(
            Path(
                "config/dataset_manifest.json"
            ).read_text(encoding="utf-8")
        )

        if (
            metadata["dataset_sha256"]
            != manifest["dataset_sha256"]
        ):
            raise ValueError(
                "Dataset SHA-256 mismatch"
            )

        summary["dataset_sha256"] = (
            metadata["dataset_sha256"]
        )

        save_metadata(
            metadata,
            run_path / "dataset_metadata.json"
        )

        # 3. Prepare data

        logger.info("Preparing dataset splits")

        (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test
        ) = prepare_data(df, config)

        split_report = {}

        for name, X, y in [
            ("training", X_train, y_train),
            ("validation", X_val, y_val),
            ("testing", X_test, y_test)
        ]:

            split_report[name] = {
                "rows": len(X),
                "positives": int(y.sum()),
                "positive_rate": float(y.mean())
            }

        save_metadata(
            split_report,
            run_path / "dataset_splits.json"
        )

        # 4. Train model

        logger.info("Training model")

        model, training_seconds = train_model(
            X_train,
            y_train,
            config
        )

        summary["algorithm"] = (
            type(model).__name__
        )

        summary["training_time_seconds"] = (
            training_seconds
        )

        # 5. Optimize threshold

        logger.info("Selecting threshold")

        threshold_report = select_threshold(
            model,
            X_val,
            y_val,
            config
        )

        save_metadata(
            threshold_report,
            run_path / "threshold_report.json"
        )

        if threshold_report["threshold"] is None:

            summary["status"] = "REJECTED"

            summary["reason"] = (
                "No valid classification threshold"
            )

            exit_code = 2

            logger.warning(summary["reason"])

            return exit_code

        effective_config = copy.deepcopy(config)

        effective_config["model"]["threshold"] = (
            threshold_report["threshold"]
        )

        summary["threshold"] = (
            threshold_report["threshold"]
        )

        save_metadata(
            effective_config,
            run_path / "effective_configuration.json"
        )

        # 6. Evaluate model

        logger.info("Evaluating model")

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

        save_metadata(
            metrics,
            run_path / "model_metrics.json"
        )

        save_metadata(
            baseline,
            run_path / "baseline_metrics.json"
        )

        # 7. Quality gates

        logger.info("Executing quality gates")

        quality_report = check_quality_gates(
            metrics,
            baseline,
            effective_config
        )

        save_metadata(
            quality_report,
            run_path / "quality_report.json"
        )

        summary["accepted_with_tolerance"] = (
            quality_report[
                "accepted_with_tolerance"
            ]
        )

        if not quality_report["passed"]:

            summary["status"] = "REJECTED"

            summary["reason"] = (
                "Quality gates failed"
            )

            exit_code = 2

            logger.warning(summary["reason"])

            return exit_code

        # 8. Save approved academic model

        logger.info("Saving accepted model")

        model_path = run_path / "model.joblib"

        joblib.dump(
            model,
            model_path
        )

        summary["model_sha256"] = (
            calculate_sha256(model_path)
        )

        summary["model_size_bytes"] = (
            model_path.stat().st_size
        )

        inference_metadata = {
            "run_id": run_id,
            "algorithm": type(model).__name__,
            "features": config["data"]["features"],
            "threshold": summary["threshold"],
            "model_sha256": summary["model_sha256"],
            "dataset_sha256": summary["dataset_sha256"],
            "git_commit": summary["git_commit"],
            "governance": config["governance"]
        }

        save_metadata(
            inference_metadata,
            run_path / "inference_metadata.json"
        )

        summary["status"] = "PASSED"

        summary["production_approval"] = (
            config["governance"]["production_approval"]
        )

        exit_code = 0

    except Exception as error:

        logger.exception("Pipeline execution failed")

        summary["status"] = "ERROR"
        summary["error"] = str(error)

        exit_code = 1

    finally:

        summary["finished_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        summary["total_time_seconds"] = (
            time.perf_counter() - start
        )

        summary["exit_code"] = exit_code

        save_metadata(
            summary,
            run_path / "run_summary.json"
        )

        logger.info(
            "Pipeline status: %s",
            summary["status"]
        )

        logger.info(
            "Run ID: %s",
            run_id
        )

        logger.info(
            "Artifacts: %s",
            run_path
        )

    return exit_code


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/config.yaml"
    )

    args = parser.parse_args()

    sys.exit(
        run_pipeline(args.config)
    )
    
