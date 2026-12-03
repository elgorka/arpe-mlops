
import hashlib
import json

from src.data_version import (
    calculate_sha256,
    generate_data_metadata,
    save_metadata
)


def test_known_sha256(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_bytes(b"ARPE")

    expected = hashlib.sha256(
        b"ARPE"
    ).hexdigest()

    assert calculate_sha256(file) == expected


def test_hash_changes_after_modification(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_text("Original")

    original_hash = calculate_sha256(file)

    file.write_text("Modified")

    modified_hash = calculate_sha256(file)

    assert original_hash != modified_hash


def test_dataset_metadata(
    tmp_path,
    sample_dataset
):

    file = tmp_path / "dataset.csv"

    sample_dataset.to_csv(
        file,
        index=False
    )

    metadata = generate_data_metadata(
        file,
        sample_dataset
    )

    assert metadata["rows"] == len(sample_dataset)

    assert metadata["dataset_sha256"] == (
        calculate_sha256(file)
    )


def test_save_metadata(tmp_path):

    file = tmp_path / "metadata.json"

    expected = {
        "project": "ARPE",
        "version": "0.2.0"
    }

    save_metadata(expected, file)

    actual = json.loads(
        file.read_text()
    )

    assert actual == expected
    
