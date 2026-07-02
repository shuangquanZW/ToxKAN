"""Unified training entrypoint for VNN, BINN, DNN, and AttRethinkNet baselines."""

from __future__ import annotations

import argparse
import importlib
import os

import numpy as np
import pandas as pd
import torch

import config
import metrics
from timing import timed_call, timing_row

NUM_GENE_GO, NUM_GO, NUM_GO_KE, NUM_KE, NUM_KE_KE = 25335, 28539, 29959, 1381, 1769

MODULES = {
    ("vnn", "binary"): ("dl.VNN.VNN", "VNN", "VNNDataModule"),
    ("vnn", "multilabel"): ("dl.VNN.VNNMultilabel", "VNN", "VNNDataModule"),
    ("binn", "binary"): ("dl.BINN.BINN", "BINN", "BINNDataModule"),
    ("binn", "multilabel"): ("dl.BINN.BINNMultilabel", "BINN", "BINNDataModule"),
    ("dnn", "binary"): ("dl.DNN.DNN", "DNN", "DNNDataModule"),
    ("dnn", "multilabel"): ("dl.DNN.DNN", "DNN", "DNNDataModule"),
    ("arn", "binary"): (
        "dl.AttRethinkNet.AttRethinkNet",
        "AttRethinkNetTrainer",
        "AttRethinkNetDataModule",
    ),
    ("arn", "multilabel"): (
        "dl.AttRethinkNet.AttRethinkNetMultilabel",
        "AttRethinkNetTrainer",
        "AttRethinkNetDataModule",
    ),
}


def parse_seeds(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def organ_of(dataset: str) -> str | None:
    return {"all": None, "liver": "liver", "kidney": "kidney"}[dataset]


def get_classes(model: str, task: str):
    module_name, model_name, dm_name = MODULES[(model, task)]
    module = importlib.import_module(module_name)
    return getattr(module, model_name), getattr(module, dm_name)


def build_model(model: str, task: str, args, ModelClass):
    num_labels = 1 if task == "binary" else config.NUM_LABELS
    if model in ("vnn", "binn"):
        return ModelClass(
            num_gene_go=NUM_GENE_GO,
            num_go=NUM_GO,
            num_go_ke=NUM_GO_KE,
            num_ke=NUM_KE,
            num_ke_ke=NUM_KE_KE,
            num_neurals=args.num_neurals,
            num_labels=num_labels,
            data_dir=args.data_dir,
        )
    if model == "dnn":
        return ModelClass(args.num_neurals, num_labels=num_labels)
    if model == "arn":
        return ModelClass(num_labels=num_labels)
    raise ValueError(f"unknown model: {model}")


def build_trainer(args, model: str, task: str, dataset: str, seed: int):
    from pytorch_lightning import Trainer
    from pytorch_lightning.loggers import TensorBoardLogger

    logger = TensorBoardLogger(
        save_dir=config.LOGS_DIR,
        name=f"{model}/{task}",
        version=f"{dataset}/seed_{seed}",
    )
    return Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=f"logs/{model}/{task}/{dataset}",
    )


def metric_row(task: str, callback_metrics, seed: int) -> dict:
    if task == "binary":
        return {
            "seed": seed,
            "AUC": (
                float(callback_metrics["test_auc"].item())
                if "test_auc" in callback_metrics
                else np.nan
            ),
            "ACC": (
                float(callback_metrics["test_acc"].item())
                if "test_acc" in callback_metrics
                else np.nan
            ),
            "F1": (
                float(callback_metrics["test_f1"].item())
                if "test_f1" in callback_metrics
                else np.nan
            ),
        }
    return {
        "seed": seed,
        "Ham": (
            float(callback_metrics["test_ham"].item())
            if "test_ham" in callback_metrics
            else np.nan
        ),
        "ACC": (
            float(callback_metrics["test_acc"].item())
            if "test_acc" in callback_metrics
            else np.nan
        ),
        "F1": (
            float(callback_metrics["test_f1"].item())
            if "test_f1" in callback_metrics
            else np.nan
        ),
    }


def run_seed(args, model: str, task: str, dataset: str, seed: int) -> dict:
    from torch.utils.data import DataLoader, TensorDataset
    from toxkan_data import load_external

    ModelClass, DMClass = get_classes(model, task)
    organ = organ_of(dataset)
    __import__("pytorch_lightning").seed_everything(seed)

    dm = DMClass(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_state=seed,
        organ=organ,
        task=task,
    )
    model_obj = build_model(model, task, args, ModelClass)
    trainer = build_trainer(args, model, task, dataset, seed)

    _, train_seconds = timed_call(trainer.fit, model_obj, datamodule=dm)
    if args.external:
        expr_e, comp_e, label_e = load_external(organ, task, args.data_dir)
        ds = TensorDataset(
            torch.tensor(expr_e, dtype=torch.float32),
            torch.tensor(comp_e, dtype=torch.float32),
            torch.tensor(label_e, dtype=torch.float32),
        )
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.num_workers
        )
        _, test_seconds = timed_call(trainer.test, model_obj, dataloaders=loader)
        n_test = len(ds)
    else:
        _, test_seconds = timed_call(trainer.test, model_obj, datamodule=dm)
        n_test = len(dm.test_dataset)

    row = metric_row(task, trainer.callback_metrics, seed)
    row.update(timing_row(train_seconds, test_seconds, n_test))

    ckpt_dir = (
        f"{config.CKPT_DIR}/{dataset}/{model}"
        if task == "binary"
        else f"{config.MULTILABEL_CKPT_DIR}/{dataset}/{model}"
    )
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model_obj.state_dict(), f"{ckpt_dir}/seed_{seed}.pt")
    return row


def main(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("medium")
    seeds = [42] if args.external else parse_seeds(args.seeds)
    rows = []
    for seed in seeds:
        try:
            rows.append(run_seed(args, args.model, args.task, args.dataset, seed))
        except Exception as e:  # noqa: BLE001
            print(f"[{args.model}/{args.task} seed {seed}] failed: {e}")
            rows.append(metric_row(args.task, {}, seed))

    out_dir = f"{config.EVIDENCE_DIR}/{args.task}"
    os.makedirs(out_dir, exist_ok=True)
    cols = metrics.BINARY_COLS if args.task == "binary" else metrics.MULTILABEL_COLS
    pd.DataFrame(rows, columns=cols).to_csv(
        f"{out_dir}/{args.model.upper()}_{args.dataset}.csv", index=False
    )
    print(f"wrote {out_dir}/{args.model.upper()}_{args.dataset}.csv")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Baseline training")
    p.add_argument("--model", choices=["vnn", "binn", "dnn", "arn"], required=True)
    p.add_argument("--task", choices=["binary", "multilabel"], default="binary")
    p.add_argument("--dataset", choices=["all", "liver", "kidney"], default="liver")
    p.add_argument("--seeds", type=str, default="2,12,22,32,42")
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--num_neurals", type=int, default=8)
    p.add_argument("--accelerator", type=str, default="gpu")
    p.add_argument("--devices", type=int, default=[1])
    p.add_argument("--data_dir", type=str, default=config.DATA_DIR)
    p.add_argument("--external", action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
