import numpy as np
import pandas as pd

import torch
from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics import Metric, Precision, Recall, F1Score, HammingDistance

import pytorch_lightning as pl
from transformers import get_linear_schedule_with_warmup  # 用于学习率预热

from model.Loss import ToxKANLoss
from model.ToxKANLayers import ToxKANLayer
from model.Attribution import *
from toxkan_data import (
    move_device,
    load_data,
    create_tensor,
    load_graph_edges,
    load_external,
    split_index,
    select_tensor,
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


class DataModule(pl.LightningDataModule):

    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 32,
        num_workers: int = 16,
        random_state: int = 42,
        organ: str | None = None,
        task: str = "multilabel",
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


class ToxKAN(pl.LightningModule):

    def __init__(
        self,
        num_go: int,
        num_ke: int,
        num_neurals: int = 2,
        grid_size: int = 2,
        bias: bool = True,
        aggregation: str = "mean",
        num_labels: int = 1,
        alpha: float = 0.3,
        lr: float = 1e-3,
        data_dir: str = "data",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = data_dir
        self.kan = ToxKANLayer(
            num_go,
            num_ke,
            num_neurals,
            grid_size,
            bias,
            aggregation,
            num_labels=num_labels,
        )
        # 记录训练步数，用于学习率预热
        self.total_steps = 0
        # 损失函数
        self.loss_function = ToxKANLoss(aggregation, alpha)
        # 评估器
        self.ham_evaluator = HammingDistance("multilabel", num_labels=num_labels)
        self.acc_evaluator = SubsetAccuracy(num_labels=num_labels)
        self.precision_evaluator = Precision("multilabel", num_labels=num_labels)
        self.recall_evaluator = Recall("multilabel", num_labels=num_labels)
        self.f1_evaluator = F1Score("multilabel", num_labels=num_labels)

    def setup(self, stage: str | None = None) -> None:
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

    def test_step(self, batch: Tensor, batch_idx: int) -> dict[str, float]:
        gene, compound_state, label = batch
        pred, _ = self(gene, *self.edge_indices, compound_state)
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
        # 返回当前步的指标
        return {
            "ham": ham.item(),
            "acc": acc.item(),
            "precision": precision.item(),
            "recall": recall.item(),
            "f1": f1.item(),
        }

    def predict_step(self, batch: Tensor) -> Tensor:
        gene, compound_state, _ = batch
        pred, _ = self(gene, *self.edge_indices, compound_state)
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

    def ridge_explain(self, drug: str) -> list[dict[str, dict[int, float]]] | None:
        drug = drug.split("_")[0]
        expr, compound, _ = load_data(None, "binary", self.data_dir)
        expr, compound = create_tensor(expr, compound, device=self.device)
        # get test data
        metadata = pd.read_csv(f"{self.data_dir}/source/metadata.csv")
        metadata = metadata[
            (metadata["dose"] != "control") & (metadata["compound"] == drug)
        ]
        index = metadata["index"].tolist()
        if not index:
            print(f"No test data found for drug: {drug}")
            return None
        expr = expr[index]
        compound = compound[index]
        self.edge_indices = move_device(*self.edge_indices, device=self.device)
        gene_go, go_ke, ke_ke, _ = self.edge_indices
        model = self.kan.eval().to(self.device)
        pred, state_pred = model.get_states(
            expr, *self.edge_indices, compound  # type: ignore
        )
        pred = pred.detach().cpu().squeeze().numpy()
        state_pred = state_pred.detach().cpu().numpy()
        num_labels = int(self.hparams.get("num_labels", pred.shape[1]))
        num_genes = expr.shape[1]
        num_go = self.kan.gene2go.num_nodes
        num_ke = self.kan.go2ke.num_nodes
        results: list[dict[str, dict[int, float]]] = []

        for k in range(num_labels):
            y = pred[:, k]
            x = state_pred[:, k]
            ridge = Ridge(alpha=0.3, fit_intercept=True)
            ridge.fit(x, y)
            coefs = torch.tensor(ridge.coef_, dtype=torch.float32, device=self.device)
            gene_coefs = coefs[:num_genes]
            go_coefs = coefs[num_genes : num_genes + num_go]
            ke_coefs = coefs[num_genes + num_go : num_genes + num_go + num_ke]
            go_children = scatter(gene_coefs[gene_go[0]], gene_go[1], dim_size=num_go)
            go_children[go_children == 0] = 1
            ke_children = scatter(go_coefs[go_ke[0]], go_ke[1], dim_size=num_ke)
            ke_children[ke_children < 0.2] = 1
            ke_ke_children = scatter(ke_coefs[ke_ke[0]], ke_ke[1], dim_size=num_ke)
            ke_ke_children[ke_ke_children < 0.2] = 1
            go_coefs = go_coefs / go_children
            ke_coefs = ke_coefs / ke_children / ke_ke_children
            gene_dict = {i: float(gene_coefs[i].item()) for i in range(len(gene_coefs))}
            go_dict = {i: float(go_coefs[i].item()) for i in range(len(go_coefs))}
            ke_dict = {i: float(ke_coefs[i].item()) for i in range(len(ke_coefs))}
            results.append({"gene": gene_dict, "go": go_dict, "ke": ke_dict})

        return results
