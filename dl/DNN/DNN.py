import numpy as np

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import AUROC, Accuracy, F1Score, HammingDistance, Metric, Precision, Recall

import pytorch_lightning as pl
from transformers import get_linear_schedule_with_warmup

from dl.DNN.DNNLayer import DNNLayer
from toxkan_data import load_data, load_external, select_tensor, split_index


class SubsetAccuracy(Metric):
    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.threshold = threshold

    def update(self, preds: Tensor, target: Tensor) -> None:
        sample_matches = torch.all((preds >= self.threshold).long() == target, dim=1)
        self.correct += sample_matches.sum()
        self.total += target.shape[0]

    def compute(self) -> Tensor:
        return self.correct.float() / self.total


class DNNDataModule(pl.LightningDataModule):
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
        if stage in ("fit", None):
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
        if stage in ("test", None):
            self.test_dataset = TensorDataset(
                select_tensor(expr, test_i),
                select_tensor(comp, test_i),
                select_tensor(label, test_i),
            )
            ext = load_external(self.organ, self.task, self.data_dir)
            ext_i = np.arange(len(ext[0]))
            self.predict_dataset = TensorDataset(
                select_tensor(ext[0], ext_i),
                select_tensor(ext[1], ext_i),
                select_tensor(ext[2], ext_i),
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

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )


class DNN(pl.LightningModule):
    def __init__(
        self,
        num_neurals: int = 8,
        aggregation: str = "mean",
        lr: float = 1e-4,
        num_labels: int = 1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.dnn = DNNLayer(num_neurals, num_labels)
        self.total_steps = 0
        self.loss_function = nn.BCEWithLogitsLoss(reduction=aggregation)
        self.metric_task = "binary" if num_labels == 1 else "multilabel"
        self._init_metrics(num_labels)

    def _init_metrics(self, num_labels: int) -> None:
        if self.metric_task == "binary":
            self.ham_evaluator = HammingDistance("binary")
            self.auc_evaluator = AUROC("binary")
            self.acc_evaluator = Accuracy("binary")
            self.precision_evaluator = Precision("binary")
            self.recall_evaluator = Recall("binary")
            self.f1_evaluator = F1Score("binary")
            return
        self.ham_evaluator = HammingDistance("multilabel", num_labels=num_labels)
        self.acc_evaluator = SubsetAccuracy()
        self.precision_evaluator = Precision("multilabel", num_labels=num_labels)
        self.recall_evaluator = Recall("multilabel", num_labels=num_labels)
        self.f1_evaluator = F1Score("multilabel", num_labels=num_labels)

    def forward(self, gene: Tensor, compound: Tensor) -> Tensor:
        return self.dnn(gene, compound)

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        gene, compound_state, label = batch
        pred = self(gene, compound_state)
        loss = self.loss_function(pred, label)
        self.log(
            "train_loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=True
        )
        self.total_steps += 1
        return loss

    def validation_step(self, batch: Tensor, batch_idx: int, dataloader_idx: int = 0) -> None:
        gene, compound_state, label = batch
        pred = self(gene, compound_state)
        loss = self.loss_function(pred, label)
        ham = self.ham_evaluator(pred, label.long())
        self.log("val_loss", loss, prog_bar=True, logger=True, on_epoch=True)
        self.log("val_ham", ham, prog_bar=True, logger=True, on_epoch=True)

    def test_step(self, batch: Tensor, batch_idx: int) -> dict[str, float]:
        gene, compound_state, label = batch
        pred = self(gene, compound_state)
        label = label.long()
        ham = self.ham_evaluator(pred, label)
        acc = self.acc_evaluator(pred, label)
        precision = self.precision_evaluator(pred, label)
        recall = self.recall_evaluator(pred, label)
        f1 = self.f1_evaluator(pred, label)
        self.log("test_ham", ham, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_acc", acc, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_precision", precision, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_recall", recall, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_f1", f1, prog_bar=True, logger=True, on_epoch=True)
        out = {
            "ham": ham.item(),
            "acc": acc.item(),
            "precision": precision.item(),
            "recall": recall.item(),
            "f1": f1.item(),
        }
        if self.metric_task == "binary":
            auc = self.auc_evaluator(pred, label)
            self.log("test_auc", auc, prog_bar=True, logger=True, on_epoch=True)
            out["auc"] = auc.item()
        return out

    def predict_step(self, batch: Tensor) -> Tensor:
        gene, compound_state, _ = batch
        return self(gene, compound_state)

    def configure_optimizers(self):  # type: ignore
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"])
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=10,
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
