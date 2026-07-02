import numpy as np

import torch
from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics import AUROC, Accuracy, Precision, Recall, F1Score, HammingDistance

import pytorch_lightning as pl
from transformers import get_linear_schedule_with_warmup  # 用于学习率预热

from model.Loss import ToxKANLoss
from model.ToxKANLayers import ToxKANLayer
from toxkan_data import (
    move_device,
    load_data,
    load_graph_edges,
    split_index,
    select_tensor,
)


class DataModule(pl.LightningDataModule):

    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 32,
        num_workers: int = 16,
        random_state: int = 42,
        organ: str | None = None,
        task: str = "binary",
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.random_state = random_state
        self.organ = organ
        self.task = task

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        expr, comp, label = load_data(self.organ, self.task, self.data_dir)
        train_i, valid_i, test_i = split_index(len(label), self.random_state)
        if stage == "fit" or stage is None:
            self.train_dataset = TensorDataset(
                select_tensor(expr, train_i),
                select_tensor(comp, train_i),
                select_tensor(label, train_i),
            )
            self.valid_dataset = TensorDataset(
                select_tensor(expr, valid_i),
                select_tensor(comp, valid_i),
                select_tensor(label, valid_i),
            )
        if stage == "test" or stage is None:
            self.test_dataset = TensorDataset(
                select_tensor(expr, test_i),
                select_tensor(comp, test_i),
                select_tensor(label, test_i),
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )


class ToxKAN(pl.LightningModule):

    def __init__(
        self,
        num_go: int,
        num_ke: int,
        num_neurals: int = 8,
        grid_size: int = 2,
        bias: bool = True,
        aggregation: str = "mean",
        mode: str = "standard",
        num_labels: int = 1,
        alpha: float = 0.3,
        lr: float = 1e-3,
        data_dir: str = "data",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = data_dir
        self.kan = ToxKANLayer(
            num_go, num_ke, num_neurals, grid_size, bias, aggregation, mode, num_labels
        )
        # 记录训练步数，用于学习率预热
        self.total_steps = 0
        # 损失函数
        self.loss_function = ToxKANLoss(aggregation, alpha)
        # 评估器
        self.ham_evaluator = HammingDistance("binary")
        self.auc_evaluator = AUROC("binary")
        self.acc_evaluator = Accuracy("binary")
        self.precision_evaluator = Precision("binary")
        self.recall_evaluator = Recall("binary")
        self.f1_evaluator = F1Score("binary")

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            # 加载 AOP 五层图边索引，取 forward 需要的 4 条
            edges = load_graph_edges(self.data_dir)
            gene_go, go_ke, ke_ke, _, _, tissue = edges
            self.edge_indices = move_device(
                gene_go, go_ke, ke_ke, tissue, device=self.device
            )

    def forward(
        self,
        gene: Tensor,
        gene_go: Tensor,
        go_ke: Tensor,
        ke_ke: Tensor,
        tissue: Tensor,
        compound: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return self.kan(gene, gene_go, go_ke, ke_ke, tissue, compound)

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        gene, compound_state, label = batch
        pred, state_pred = self(gene, *self.edge_indices, compound_state)
        loss = self.loss_function(pred, state_pred, label)
        self.log(
            "train_loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=True
        )
        # 记录训练步数，用于学习率预热
        self.total_steps += 1
        return loss

    def validation_step(self, batch: Tensor, batch_idx: int, dataloader_idx: int = 0) -> None:
        gene, compound_state, label = batch
        pred, state_pred = self(gene, *self.edge_indices, compound_state)
        loss = self.loss_function(pred, state_pred, label)
        label = label.long()
        ham = self.ham_evaluator(pred, label)
        self.log("val_loss", loss, prog_bar=True, logger=True, on_epoch=True)
        self.log("val_ham", ham, prog_bar=True, logger=True, on_epoch=True)

    def test_step(self, batch: Tensor, batch_idx: int) -> None:
        gene, compound_state, label = batch
        pred, state_pred = self(gene, *self.edge_indices, compound_state)
        loss = self.loss_function(pred, state_pred, label)
        label = label.long()
        ham = self.ham_evaluator(pred, label)
        self.log("test_loss", loss, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_ham", ham, prog_bar=True, logger=True, on_epoch=True)

    def configure_optimizers(self):  # type: ignore
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"])
        scheduler_configs = {}
        # 计算总训练步数
        total_training_steps = self.trainer.estimated_stepping_batches
        warmup_scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=10,
            num_training_steps=total_training_steps,
        )
        scheduler_configs = {
            "scheduler": warmup_scheduler,
            "interval": "step",
            "frequency": 1,
        }

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_configs,
        }
