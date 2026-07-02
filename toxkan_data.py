"""Data loading utilities for ToxKAN experiments."""
from __future__ import annotations

import pickle as pkl
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor

import config


def _p(data_dir: str, *parts: str) -> Path:
    return Path(data_dir).joinpath(*parts)


def load_arrays(data_dir: str = config.DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    expr = np.load(_p(data_dir, "processed", "expr.npy"))
    comp = np.load(_p(data_dir, "processed", "compound.npy"))
    return expr, comp


def load_binary_label(data_dir: str = config.DATA_DIR) -> np.ndarray:
    return np.load(_p(data_dir, "processed", "binary", "label.npy"))


def load_binary_index(organ: str | None, data_dir: str = config.DATA_DIR) -> np.ndarray:
    if organ in ("liver", "kidney"):
        return np.load(_p(data_dir, "processed", "binary", f"{organ}_index.npy"))
    expr, _ = load_arrays(data_dir)
    return np.arange(expr.shape[0])


def load_multilabel(
    organ: str | None, data_dir: str = config.DATA_DIR
) -> tuple[np.ndarray, np.ndarray]:
    prefix = organ if organ in ("liver", "kidney") else "multi"
    idx = np.load(_p(data_dir, "processed", "multilabel", f"{prefix}_index.npy"))
    label = np.load(_p(data_dir, "processed", "multilabel", f"{prefix}_label.npy"))
    return idx, label


def load_data(
    organ: str | None = None,
    task: str = "binary",
    data_dir: str = config.DATA_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    expr, comp = load_arrays(data_dir)
    if task == "binary":
        idx = load_binary_index(organ, data_dir)
        label = load_binary_label(data_dir)
        return expr[idx], comp[idx], label[idx]
    if task == "multilabel":
        idx, label = load_multilabel(organ, data_dir)
        return expr[idx], comp[idx], label
    raise ValueError(f"unknown task: {task}")


def load_external(
    organ: str | None = None,
    task: str = "binary",
    data_dir: str = config.DATA_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    label_name = "multilabel" if task == "multilabel" else "label"
    if organ in ("liver", "kidney"):
        prefix = f"drug_matrix_{organ}"
        expr = np.load(_p(data_dir, "processed", "external", f"{prefix}.npy"))
        comp = np.load(_p(data_dir, "processed", "external", f"{prefix}_compound.npy"))
        label = np.load(_p(data_dir, "processed", "external", f"{prefix}_{label_name}.npy"))
        return expr, comp, label
    expr = np.load(_p(data_dir, "processed", "external", "drug_matrix.npy"))
    comp = np.load(_p(data_dir, "processed", "external", "drug_matrix_compound.npy"))
    label = np.load(_p(data_dir, "processed", "external", f"drug_matrix_{label_name}.npy"))
    return expr, comp, label


def load_graph_edges(data_dir: str = config.DATA_DIR) -> tuple[Tensor, ...]:
    names = ["gene_go_bp.npy", "go_ke_bp.npy", "ke_ke.npy", "mie.npy", "cell.npy", "tissue.npy"]
    return tuple(
        torch.tensor(np.load(_p(data_dir, "graph", name)), dtype=torch.long)
        for name in names
    )


def split_index(n: int, random_state: int = 42) -> tuple[list[int], list[int], list[int]]:
    index = np.arange(n)
    train, no_train = train_test_split(index, test_size=0.4, random_state=random_state)
    valid, test = train_test_split(no_train, test_size=0.5, random_state=random_state)
    return list(train), list(valid), list(test)


def select_tensor(data: np.ndarray, index: Any) -> Tensor:
    return torch.tensor(data[index], dtype=torch.float32)


def create_tensor(*data: np.ndarray, device) -> list[Tensor]:
    return [torch.tensor(d, dtype=torch.float32, requires_grad=True, device=device) for d in data]


def move_device(*args: Tensor, device) -> tuple[Tensor, ...]:
    return tuple(x.to(device) for x in args)


def load_baseline_dict(data_dir: str = config.DATA_DIR):
    with open(_p(data_dir, "pkl", "baseline_index.pkl"), "rb") as f:
        return pkl.load(f)


def get_baseline_index(baseline_dict, comp_name: str) -> list:
    for (name, _, _, _), indices in baseline_dict.items():
        if name == comp_name:
            return indices
    return []


def get_sample_index(baseline_dict, comp_name: str) -> list:
    return [
        idx
        for (name, level, _, _), indices in baseline_dict.items()
        if name == comp_name and level != "control"
        for idx in indices
    ]
