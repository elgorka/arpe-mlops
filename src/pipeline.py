
import argparse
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
    generate_data_metadata,
    calculate_sha256,
    save_metadata
)

from src.train import (
    prepare_data,
    train_model
)

from src.evaluate import (
    evaluate_model,
    evaluate_baseline
)

from src.quality_gates import check_quality_gates


def run_pipeline(config_file="config/config.yaml"):

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
        + "-"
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
            "%(levelname)s | "
            "%(message)s"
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

    start = time.perf_counter()

    summary = {
        "run_id": run_id,
        "status": "RUNNING",
        "started_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    exit_code = 1

    try:

        logger.info("Starting ARPE pipeline")

        # 1. Load configuration

        config = yaml.safe_load(
            Path(config_file).read_text()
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

        # 2. Load data

        logger.info("Loading dataset")

        dataset_path = Path(
            config["data"]["path"]
        )

        df = pd.read_csv(dataset_path)

        # 3. Validate data

        logger.info("Validating dataset")

        validation = validate_dataset(
            df,
            config["data"]["validation"]
        )

        save_metadata(
            validation,
            run_path / "data_validation.json"
        )

        # 4. Generate data metadata

        metadata = generate_data_metadata(
            dataset_path,
            df
        )

        manifest = json.loads(
            Path(
                "config/dataset_manifest.json"
            ).read_text()
        )

        if (
            metadata["dataset_sha256"]
            != manifest["dataset_sha256"]
        ):
            raise ValueError(
                "Dataset hash does not match manifest"
            )

        save_metadata(
            metadata,
            run_path / "dataset_metadata.json"
        )

        summary["dataset_sha256"] = (
            metadata["dataset_sha256"]
        )

        # 5. Prepare training and test data

        logger.info("Preparing training data")

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = prepare_data(df, config)

        # 6. Train model

        logger.info("Training model")

        model, training_time = train_model(
            X_train,
            y_train,
            config
        )

        summary["training_time_seconds"] = (
            training_time
        )

        # 7. Evaluate model

        logger.info("Evaluating model")

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            config
        )

        baseline = evaluate_baseline(
            X_test,
            y_test,
            config
        )

        save_metadata(
            metrics,
            run_path / "model_metrics.json"
        )

        save_metadata(
            baseline,
            run_path / "baseline_metrics.json"
        )

        # 8. Check quality gates

        logger.info("Checking quality gates")

        quality = check_quality_gates(
            metrics,
            baseline,
            config
        )

        save_metadata(
            quality,
            run_path / "quality_report.json"
        )

        if not quality["passed"]:

            summary["status"] = "REJECTED"

            logger.error(
                "Model rejected by quality gates"
            )

            for check in quality["checks"]:

                if not check["passed"]:

                    logger.error(
                        "Failed gate: %s",
                        check["metric"]
                    )

            exit_code = 2

        else:

            # 9. Save approved candidate

            logger.info(
                "Saving approved model candidate"
            )

            model_path = (
                run_path / "model.joblib"
            )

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

            summary["status"] = "PASSED"

            exit_code = 0

    except Exception as error:

        summary["status"] = "ERROR"
        summary["error"] = str(error)

        logger.exception(
            "Pipeline execution failed"
        )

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
            "Final status: %s",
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
