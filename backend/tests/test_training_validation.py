import pytest

from app.training_validation import validate_training_dataset


@pytest.mark.parametrize("dataset", ["mnist", "fashion", "cifar10", "custom:cats_2026", "csv:sales-data"])
def test_accepts_supported_canonical_training_dataset_ids(dataset):
    assert validate_training_dataset(dataset) == dataset


@pytest.mark.parametrize("dataset", [
    "custom:../../private",
    "custom:/etc",
    "csv:../secrets",
    "csv:C:\\Users\\Alice\\private",
    "custom:bad/name",
    "csv:has:colon",
    "custom:",
    "MNIST",
    "remote:dataset",
    "fashion_mnist",
])
def test_rejects_invalid_or_path_like_dataset_ids(dataset):
    with pytest.raises(ValueError, match="dataset"):
        validate_training_dataset(dataset)


def test_rejects_non_string_and_empty_training_dataset():
    with pytest.raises(ValueError, match="dataset list"):
        validate_training_dataset({"custom": "cats"})
    with pytest.raises(ValueError, match="Choose a dataset first"):
        validate_training_dataset("  ")


def test_caps_dataset_name_to_same_limit_as_upload_slug():
    name = "a" * 65
    with pytest.raises(ValueError, match="safe CNNbuddy dataset ID"):
        validate_training_dataset(f"custom:{name}")
    assert validate_training_dataset(f"custom:{'a' * 64}") == f"custom:{'a' * 64}"
