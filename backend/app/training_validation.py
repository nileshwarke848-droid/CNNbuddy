"""Pure input checks shared by the local training endpoint and its tests."""
from __future__ import annotations

from .tables import slugify

_BUILTIN_DATASETS = {"mnist", "fashion", "cifar10"}
_CUSTOM_DATASET_KINDS = {"custom", "csv"}
_MAX_DATASET_SLUG_LENGTH = 64


def validate_training_dataset(value: object) -> str:
    """Accept only listed built-ins or canonical local dataset IDs.

    Dataset IDs become filesystem paths later in the training pipeline. Require
    the same safe slug used at upload time so crafted API/tool arguments cannot
    escape the custom/CSV data folders.
    """
    if not isinstance(value, str):
        raise ValueError("Choose a dataset from CNNbuddy's dataset list before training.")
    dataset = value.strip()
    if not dataset:
        raise ValueError("Choose a dataset first. CNNbuddy does not select or bundle training data by default.")
    if dataset in _BUILTIN_DATASETS:
        return dataset

    kind, separator, name = dataset.partition(":")
    if not separator or kind not in _CUSTOM_DATASET_KINDS:
        raise ValueError("Choose a built-in, custom, or CSV dataset from CNNbuddy's dataset list.")
    slug = slugify(name)[:_MAX_DATASET_SLUG_LENGTH]
    if not slug or name != slug:
        raise ValueError("That dataset name is not a safe CNNbuddy dataset ID. Choose it from the dataset list.")
    return f"{kind}:{slug}"
