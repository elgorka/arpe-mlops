
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def generate_data_metadata(file_path, df):

    file_path = Path(file_path)

    metadata = {
        "dataset_name": file_path.name,
        "dataset_sha256": calculate_sha256(file_path),
        "size_bytes": file_path.stat().st_size,
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "positive_count": int(df["is_kev"].sum()),
        "positive_rate": float(df["is_kev"].mean()),
        "sources": [
            "FIRST EPSS",
            "CISA KEV"
        ],
        "source_snapshot_date": None,
        "registered_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    return metadata


def save_metadata(metadata, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )
