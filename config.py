"""Global constants and repository paths."""
import os

DATA_DIR = os.environ.get("TOXKAN_DATA", "data")

NUM_GENES = 15375
NUM_GO = 28539
NUM_KE = 1381
NUM_LABELS = 19
COMPOUND_DIM = 2048

K_FCGS = 500
DEG_LOG2FC = 0.5
DEG_FDR = 0.05
CORE_GENE_LOG2FC = 0.4
CORE_GENE_ATTR = 0.25
SEEDS = [2, 12, 22, 32, 42]
DEFAULT_NUM_SAMPLES = 5750

GRAPH = {
    "gene_go": "data/graph/gene_go_bp.npy",
    "go_ke": "data/graph/go_ke_bp.npy",
    "ke_ke": "data/graph/ke_ke.npy",
    "mie": "data/graph/mie.npy",
    "cell": "data/graph/cell.npy",
    "tissue": "data/graph/tissue.npy",
}

PROCESSED = {
    "expr": "data/processed/expr.npy",
    "compound": "data/processed/compound.npy",
    "state": "data/processed/state.npy",
    "states": "data/processed/states.npy",
    "gene_label": "data/processed/gene_label.npy",
}
BINARY_LABEL = "data/processed/binary/label.npy"
BINARY_LABEL_DRUG = "data/processed/binary/label_drug.npy"
BINARY_INDEX = {
    "liver": "data/processed/binary/liver_index.npy",
    "kidney": "data/processed/binary/kidney_index.npy",
}
MULTILABEL = {
    "multi_index": "data/processed/multilabel/multi_index.npy",
    "multi_label": "data/processed/multilabel/multi_label.npy",
    "liver_index": "data/processed/multilabel/liver_index.npy",
    "liver_label": "data/processed/multilabel/liver_label.npy",
    "kidney_index": "data/processed/multilabel/kidney_index.npy",
    "kidney_label": "data/processed/multilabel/kidney_label.npy",
}

EXTERNAL = {
    "expr": "data/processed/external/drug_matrix.npy",
    "compound": "data/processed/external/drug_matrix_compound.npy",
    "label": "data/processed/external/drug_matrix_label.npy",
    "multilabel": "data/processed/external/drug_matrix_multilabel.npy",
    "liver_expr": "data/processed/external/drug_matrix_liver.npy",
    "liver_compound": "data/processed/external/drug_matrix_liver_compound.npy",
    "liver_label": "data/processed/external/drug_matrix_liver_label.npy",
    "liver_multilabel": "data/processed/external/drug_matrix_liver_multilabel.npy",
    "kidney_expr": "data/processed/external/drug_matrix_kidney.npy",
    "kidney_compound": "data/processed/external/drug_matrix_kidney_compound.npy",
    "kidney_label": "data/processed/external/drug_matrix_kidney_label.npy",
    "kidney_multilabel": "data/processed/external/drug_matrix_kidney_multilabel.npy",
}

BASELINE_INDEX = "data/pkl/baseline_index.pkl"

LOGS_DIR = "logs"
EVIDENCE_DIR = "evidence"
CKPT_DIR = "binary/pt"
MULTILABEL_CKPT_DIR = "multilabel"
EXPLAIN_DIR = "explain/ToxKAN"
