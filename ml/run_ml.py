"""Run classical ML baselines on the multilabel external-validation task."""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import lightgbm as lgb
import xgboost as xgb

import config
from metrics import multilabel_metrics
from ml.util import organ_from_dataset, preprocess_data


def build_model(name: str):
    if name == "dt":
        return DecisionTreeClassifier(max_depth=5, max_features="sqrt", random_state=42)
    if name == "rf":
        return RandomForestClassifier(
            max_depth=5, max_features="sqrt", n_jobs=-1, random_state=42
        )
    if name == "knn":
        return KNeighborsClassifier(algorithm="kd_tree")
    if name == "lr":
        return LogisticRegression(
            solver="saga", max_iter=100, n_jobs=-1, random_state=42
        )
    if name == "nb":
        return BernoulliNB()
    if name == "lsvc":
        return LinearSVC(max_iter=100, random_state=42)
    if name == "lgb":
        return lgb.LGBMClassifier(
            n_jobs=-1, verbose=-1, max_iter=100, learning_rate=5e-3, random_state=42
        )
    if name == "xgb":
        return xgb.XGBClassifier(
            n_jobs=-1, verbosity=0, max_iter=100, learning_rate=5e-3, random_state=42
        )
    raise ValueError(f"unknown model: {name}")


def run_one(model_name: str, dataset: str) -> None:
    organ = organ_from_dataset(dataset)
    rows = []
    for seed in config.SEEDS:
        x_train, _, y_train, _, x_external, y_external = preprocess_data(seed, organ)
        clf = MultiOutputClassifier(build_model(model_name))
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_external)
        ham, acc, f1 = multilabel_metrics(y_external, y_pred)
        rows.append({"seed": seed, "Ham": ham, "ACC": acc, "F1": f1})

    out_dir = ROOT / config.EVIDENCE_DIR / "ml"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{model_name.upper()}_{dataset}.csv"
    pd.DataFrame(rows, columns=["seed", "Ham", "ACC", "F1"]).to_csv(
        out_file, index=False
    )
    print(f"wrote {out_file}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Classical ML multilabel baselines")
    p.add_argument("--dataset", choices=["all", "liver", "kidney"], default="all")
    p.add_argument(
        "--models",
        default="lgb,xgb",
        help="Comma-separated: dt,rf,knn,lr,nb,lsvc,lgb,xgb",
    )
    return p


def main(args: argparse.Namespace) -> None:
    warnings.filterwarnings("ignore")
    for model_name in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_one(model_name, args.dataset)


if __name__ == "__main__":
    main(build_parser().parse_args())
