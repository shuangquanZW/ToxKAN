import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics import Metric
from torchmetrics import AUROC, Accuracy, Precision, Recall, F1Score, HammingDistance

import pytorch_lightning as pl
from transformers import get_linear_schedule_with_warmup  # 用于学习率预热

from dl.BINN.BINNLayer import BINNLayer
from toxkan_data import (
    load_data,
    create_tensor,
    move_device,
    load_graph_edges,
    load_external,
    split_index,
    select_tensor,
    load_arrays,
)


class SubsetAccuracy(Metric):

    def __init__(self, num_labels: int, threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.num_labels = num_labels  # 标签数量
        self.threshold = threshold  # 概率阈值

    def update(self, preds: Tensor, target: Tensor) -> None:
        if preds.dtype == torch.float32:
            preds = (preds >= self.threshold).float()
        sample_matches = torch.all(preds == target, dim=1)
        self.correct += sample_matches.sum()
        self.total += target.shape[0]

    def compute(self) -> Tensor:
        return self.correct.float() / self.total  # type: ignore


class BINNDataModule(pl.LightningDataModule):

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


class BINN(pl.LightningModule):

    def __init__(
        self,
        num_gene_go: int,
        num_go: int,
        num_go_ke: int,
        num_ke: int,
        num_ke_ke: int,
        num_neurals: int = 8,
        aggregation: str = "mean",
        lr: float = 1e-3,
        num_labels: int = 1,
        data_dir: str = "data",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = data_dir
        self.binn = BINNLayer(
            num_gene_go, num_go, num_go_ke, num_ke, num_ke_ke, num_neurals, num_labels
        )
        # 记录训练步数，用于学习率预热
        self.total_steps = 0
        # 损失函数
        self.loss_function = nn.BCEWithLogitsLoss(reduction=aggregation)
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
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.binn(gene, gene_go, go_ke, ke_ke, tissue, compound)

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        gene, compound_state, label = batch
        pred = self(gene, *self.edge_indices, compound_state)
        loss = self.loss_function(pred, label)
        self.log(
            "train_loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=True
        )
        # 记录训练步数，用于学习率预热
        self.total_steps += 1
        return loss

    def validation_step(self, batch: Tensor, batch_idx: int, dataloader_idx: int = 0) -> None:
        gene, compound_state, label = batch
        pred = self(gene, *self.edge_indices, compound_state)
        loss = self.loss_function(pred, label)
        label = label.long()
        ham = self.ham_evaluator(pred, label)
        self.log("val_loss", loss, prog_bar=True, logger=True, on_epoch=True)
        self.log("val_ham", ham, prog_bar=True, logger=True, on_epoch=True)

    def test_step(self, batch: Tensor, batch_idx: int) -> dict[str, float]:
        gene, compound_state, label = batch
        pred = self(gene, *self.edge_indices, compound_state)
        label = label.long()
        ham = self.ham_evaluator(pred, label)
        auc = self.auc_evaluator(pred, label)
        acc = self.acc_evaluator(pred, label)
        precision = self.precision_evaluator(pred, label)
        recall = self.recall_evaluator(pred, label)
        f1 = self.f1_evaluator(pred, label)
        self.log("test_ham", ham, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_auc", auc, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_acc", acc, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_precision", precision, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_recall", recall, prog_bar=True, logger=True, on_epoch=True)
        self.log("test_f1", f1, prog_bar=True, logger=True, on_epoch=True)
        # 返回当前步的指标
        return {
            "ham": ham.item(),
            "auc": auc.item(),
            "acc": acc.item(),
            "precision": precision.item(),
            "recall": recall.item(),
            "f1": f1.item(),
        }

    def predict_step(self, batch: Tensor) -> Tensor:
        gene, compound_state, _ = batch
        pred = self(gene, *self.edge_indices, compound_state)
        return pred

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

    def get_background_data(self, batch: str) -> Tensor:
        metadata = pd.read_csv(f"{self.data_dir}/source/metadata.csv")
        metadata_batch = metadata[metadata["batch"] == int(batch)]
        num_class = int(metadata_batch["class"].tolist()[0])
        class_index = metadata[metadata["class"] == num_class].index.tolist()
        expr, _ = load_arrays(self.data_dir)
        expr = torch.from_numpy(expr).to(self.device)
        background_data = expr[class_index]
        return background_data

    def get_mask_gene_index(self, drug_batch: str) -> list[int]:
        df = pd.read_csv(f"./volcano/{drug_batch}.csv")
        mask_gene_index = []
        for idx, row in df.iterrows():
            if row["log2FC"] >= 0.5 and row["FDR"] <= 0.05:
                mask_gene_index.append(idx)
        return mask_gene_index

    def get_mask(
        self, drug_batch: str
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        import random

        drug, batch = drug_batch.split("_")
        background_data = self.get_background_data(batch)
        mask_gene_index = self.get_mask_gene_index(drug_batch)
        # preprocess data
        expr, compound, label = load_data()
        expr, label, compound = create_tensor(expr, label, compound, device=self.device)
        # get test data
        metadata = pd.read_csv("./data/source/metadata.csv")
        metadata = metadata[
            (metadata["dose"] != "control") & (metadata["compound"] == drug)
        ]
        index = metadata["index"].tolist()
        if not index:
            print(f"No test data found for drug & batch: {drug_batch}")
            return None
        expr = expr[index]
        label = label[index].long()
        compound = compound[index]
        # get mask
        random_index = random.choices(range(background_data.shape[0]), k=len(index))
        background_data = background_data[random_index]
        baseline = expr.clone()
        baseline[:, mask_gene_index] = background_data[:, mask_gene_index]
        # model
        model = self.binn.eval().to(self.device)
        self.edge_indices = move_device(*self.edge_indices, device=self.device)
        # get result
        baseline_result = model(baseline, *self.edge_indices, compound)
        test_result = model(expr, *self.edge_indices, compound)
        # evaluate
        auc_baseline = self.auc_evaluator(baseline_result, label).item()
        acc_baseline = self.acc_evaluator(baseline_result, label).item()
        precision_baseline = self.precision_evaluator(baseline_result, label).item()
        recall_baseline = self.recall_evaluator(baseline_result, label).item()
        f1_baseline = self.f1_evaluator(baseline_result, label).item()
        auc_test = self.auc_evaluator(test_result, label).item()
        acc_test = self.acc_evaluator(test_result, label).item()
        precision_test = self.precision_evaluator(test_result, label).item()
        recall_test = self.recall_evaluator(test_result, label).item()
        f1_test = self.f1_evaluator(test_result, label).item()
        baseline_dict = {
            "auc": auc_baseline,
            "acc": acc_baseline,
            "precision": precision_baseline,
            "recall": recall_baseline,
            "f1": f1_baseline,
        }
        test_dict = {
            "auc": auc_test,
            "acc": acc_test,
            "precision": precision_test,
            "recall": recall_test,
            "f1": f1_test,
        }
        return baseline_dict, test_dict

