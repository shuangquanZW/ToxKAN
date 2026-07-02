# ToxKAN

ToxKAN is an AOP-guided Kolmogorov-Arnold Network for drug toxicity prediction. It combines transcriptomic profiles, Morgan fingerprints, and a visible biological hierarchy:

```text
Gene -> GO Biological Process -> MIE -> Cell -> Tissue
```

The repository keeps three main workflows: training ToxKAN, comparing baseline models, and reproducing paper-level interpretation analyses.

## Repository Layout

```text
data/                 data files and preprocessing scripts
model/                ToxKAN layers, losses, attribution utilities
dl/                   deep-learning baselines: DNN, VNN, BINN, AttRethinkNet
ml/                   classical machine-learning baselines
scripts/analysis/     paper analysis and interpretation scripts
train_toxkan.py       binary ToxKAN training
train_toxkan_multi.py multilabel ToxKAN training
train_baseline.py     unified DL baseline training
config.py             shared paths and constants
toxkan_data.py        shared data-loading helpers
```

See `data/README.md` for the data contract and preprocessing logic.

## Environment

Use Python 3.10 or newer. Install PyTorch and `torch_scatter` for your CUDA version first, then install the remaining packages.

```powershell
conda create -n toxkan python=3.10
conda activate toxkan

pip install numpy pandas scikit-learn pytorch-lightning torchmetrics transformers tqdm
pip install rdkit lightgbm xgboost shap openpyxl tensorboard
```

For CPU smoke tests, add:

```powershell
--accelerator cpu --devices 1 --num_workers 0
```

## Data

Minimum files required for training:

```text
data/processed/expr.npy
data/processed/compound.npy
data/processed/binary/label.npy
data/processed/binary/liver_index.npy
data/processed/binary/kidney_index.npy
data/processed/multilabel/*_index.npy
data/processed/multilabel/*_label.npy
data/processed/external/drug_matrix*.npy
data/graph/gene_go_bp.npy
data/graph/go_ke_bp.npy
data/graph/ke_ke.npy
data/graph/mie.npy
data/graph/cell.npy
data/graph/tissue.npy
```

If these files exist, no preprocessing is needed before training.

## ToxKAN Training

Binary toxicity prediction:

```powershell
python train_toxkan.py --dataset liver --seeds 2,12,22,32,42
python train_toxkan.py --dataset kidney --seeds 2,12,22,32,42
python train_toxkan.py --dataset all --seeds 2,12,22,32,42
```

Multilabel pathology prediction:

```powershell
python train_toxkan_multi.py --dataset liver --seeds 2,12,22,32,42
python train_toxkan_multi.py --dataset kidney --seeds 2,12,22,32,42
python train_toxkan_multi.py --dataset all --seeds 2,12,22,32,42
```

External DrugMatrix validation:

```powershell
python train_toxkan.py --dataset liver --external
python train_toxkan_multi.py --dataset liver --external
```

Outputs:

```text
evidence/binary/ToxKAN_<dataset>.csv
evidence/multilabel/ToxKAN_<dataset>.csv
binary/pt/<dataset>/toxkan/seed_<seed>.pt
multilabel/<dataset>/toxkan/seed_<seed>.pt
logs/toxkan/<task>/<dataset>/
```

CSV files include metrics and timing columns:

```text
train_seconds, test_seconds, infer_ms_per_sample
```

## Baselines

Deep-learning baselines:

```powershell
python train_baseline.py --model dnn --task binary --dataset liver --seeds 2,12,22,32,42
python train_baseline.py --model vnn --task binary --dataset kidney --seeds 2,12,22,32,42
python train_baseline.py --model binn --task multilabel --dataset liver --seeds 2,12,22,32,42
python train_baseline.py --model arn --task multilabel --dataset kidney --seeds 2,12,22,32,42
```

Supported `--model` values: `dnn`, `vnn`, `binn`, `arn`.

Classical ML baselines:

```powershell
python ml\run_ml.py --dataset all --models lgb,xgb
python ml\run_ml.py --dataset liver --models lgb,xgb
python ml\run_ml.py --dataset kidney --models lgb,xgb
```

Supported ML models: `dt`, `rf`, `knn`, `lr`, `nb`, `lsvc`, `lgb`, `xgb`.

## Preprocessing

Preprocessing scripts live in `data/preprocess/`; source files and generated lookup tables stay separate.

Common rebuild commands:

```powershell
python data\preprocess\process_pathology.py
python data\preprocess\get_edges.py
python data\preprocess\get_nodes.py
python data\preprocess\find_paths.py
```

R scripts in `data/preprocess/` rebuild probe, gene, and GO mapping tables when the source annotations need to be regenerated.

## Interpretation Scripts

Paper-level analysis utilities are under `scripts/analysis/`. They expect intermediate directories such as `volcano/`, `go/`, `bubble/`, `explain/`, `overlap/`, `waterfall/`, and `sankey/`.

Examples:

```powershell
python scripts\analysis\get_attrubute.py --max_epochs 100
python scripts\analysis\toxkan_shap_explain.py --max_epochs 100
python scripts\analysis\toxkan_vnn_explain.py --max_epochs 100
python scripts\analysis\get_csv.py
python scripts\analysis\get_gene_overlap.py
```

These scripts are kept for paper reproduction rather than as the minimal training path.

## Data availability

All raw data utilized in this study are publicly accessible. The Open TG-GATES dataset can be retrieved from [Open TG-GATES](https://dbarchive.biosciencedbc.jp/en/open-tggates/download.html), while the external validation dataset DrugMatrix is available from [DrugMatrix](https://ntp.niehs.nih.gov/data/drugmatrix). The processed datasets are also publicly available on [Zenodo](https://zenodo.org/records/21131553).
