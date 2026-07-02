"""Train ToxKAN for multilabel pathology prediction."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

import config
import metrics
from timing import timed_call, timing_row


def parse_seeds(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def organ_of(dataset: str) -> str | None:
    return {"all": None, "liver": "liver", "kidney": "kidney"}[dataset]


def build_trainer(args, dataset: str, seed: int):
    from pytorch_lightning import Trainer
    from pytorch_lightning.loggers import TensorBoardLogger

    logger = TensorBoardLogger(
        save_dir=config.LOGS_DIR,
        name="toxkan/multilabel",
        version=f"{dataset}/seed_{seed}",
    )
    return Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=f"logs/toxkan/multilabel/{dataset}",
    )


def run_seed(args, dataset: str, seed: int) -> dict:
    from model.ToxKAN_Multilabel import DataModule, ToxKAN
    from torch.utils.data import DataLoader, TensorDataset
    from toxkan_data import load_external

    organ = organ_of(dataset)
    __import__("pytorch_lightning").seed_everything(seed)

    dm = DataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_state=seed,
        organ=organ,
        task="multilabel",
    )
    model = ToxKAN(
        num_go=args.num_go,
        num_ke=args.num_ke,
        num_neurals=args.num_neurals,
        grid_size=args.grid_size,
        num_labels=config.NUM_LABELS,
        data_dir=args.data_dir,
    )
    trainer = build_trainer(args, dataset, seed)

    _, train_seconds = timed_call(trainer.fit, model, datamodule=dm)
    if args.external:
        expr_e, comp_e, label_e = load_external(organ, "multilabel", args.data_dir)
        ds = TensorDataset(
            torch.tensor(expr_e, dtype=torch.float32),
            torch.tensor(comp_e, dtype=torch.float32),
            torch.tensor(label_e, dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
        _, test_seconds = timed_call(trainer.test, model, dataloaders=loader)
        n_test = len(ds)
    else:
        _, test_seconds = timed_call(trainer.test, model, datamodule=dm)
        n_test = len(dm.test_dataset)

    cb = trainer.callback_metrics
    row = {
        "seed": seed,
        "Ham": float(cb["test_ham"].item()) if "test_ham" in cb else np.nan,
        "ACC": float(cb["test_acc"].item()) if "test_acc" in cb else np.nan,
        "F1": float(cb["test_f1"].item()) if "test_f1" in cb else np.nan,
    }
    row.update(timing_row(train_seconds, test_seconds, n_test))

    ckpt_dir = f"{config.MULTILABEL_CKPT_DIR}/{dataset}/toxkan"
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{ckpt_dir}/seed_{seed}.pt")
    return row


def main(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("medium")
    seeds = [42] if args.external else parse_seeds(args.seeds)
    rows = []
    for seed in seeds:
        try:
            rows.append(run_seed(args, args.dataset, seed))
        except Exception as e:  # noqa: BLE001
            print(f"[seed {seed}] failed: {e}")
            rows.append({"seed": seed, "Ham": np.nan, "ACC": np.nan, "F1": np.nan})

    out_dir = f"{config.EVIDENCE_DIR}/multilabel"
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows, columns=metrics.MULTILABEL_COLS).to_csv(
        f"{out_dir}/ToxKAN_{args.dataset}.csv", index=False
    )
    print(f"wrote {out_dir}/ToxKAN_{args.dataset}.csv")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ToxKAN multilabel training")
    p.add_argument("--dataset", choices=["all", "liver", "kidney"], default="liver")
    p.add_argument("--seeds", type=str, default="2,12,22,32,42")
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--num_go", type=int, default=config.NUM_GO)
    p.add_argument("--num_ke", type=int, default=config.NUM_KE)
    p.add_argument("--num_neurals", type=int, default=2)
    p.add_argument("--grid_size", type=int, default=2)
    p.add_argument("--accelerator", type=str, default="gpu")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--data_dir", type=str, default=config.DATA_DIR)
    p.add_argument("--external", action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
