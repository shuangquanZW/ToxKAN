"""Small helpers for classical ML baselines."""
from typing import Any

import numpy as np

from toxkan_data import load_data as _load_data, load_external, split_index


def organ_from_dataset(dataset: str) -> str | None:
    return {"all": None, "liver": "liver", "kidney": "kidney"}[dataset]


def load_data(organ: str | None = None) -> tuple[np.ndarray[Any, Any], ...]:
    """Classical ML baselines use the multilabel task."""
    return _load_data(organ, "multilabel")


def split_data_index(
    random_state: int, organ: str | None = None
) -> tuple[list[int], list[int], list[int]]:
    _, _, label = load_data(organ)
    return split_index(label.shape[0], random_state)


def preprocess_data(
    random_state: int, organ: str | None = None
) -> tuple[np.ndarray[Any, Any], ...]:
    expr, comp, label = load_data(organ)
    features = np.concatenate((expr, comp), axis=1)
    train_index, _, test_index = split_data_index(random_state, organ)
    x_train = features[train_index]
    x_test = features[test_index]
    y_train = label[train_index]
    y_test = label[test_index]

    expr_pred, comp_pred, label_pred = load_external(organ, "multilabel")
    x_pred = np.concatenate((expr_pred, comp_pred), axis=1)
    return x_train, x_test, y_train, y_test, x_pred, label_pred
