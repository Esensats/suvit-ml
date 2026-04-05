"""
Training entrypoint.

Usage:
    python train_script.py [--fast]

    --fast   Reduces epochs significantly for a quick smoke-test run.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

from churn.classification.ensemble import EnsembleTwoStageClassifier
from churn.classification.lgbm import LGBMChurnClassifier
from churn.classification.mlp import MLPClassifier
from churn.classification.twostage import TwoStageClassifier
from churn.clustering.hdbscan import HDBSCANClusterer
from churn.config import HDBSCANConfig, MLPConfig, PipelineConfig, UMAPConfig, VAEConfig
from churn.encoding.vae import BetaVAE
from churn.features.composite import CompositeFeatureExtractor
from churn.features.static import StaticFeatureExtractor
from churn.features.temporal import TemporalFeatureExtractor, TemporalMatrixBuilder
from churn.loaders.csv import CSVDataLoader
from churn.pipeline.inference import InferencePipeline
from churn.pipeline.train import TrainingPipeline
from churn.reduction.umap import UMAPReducer


def build_config(fast: bool, use_lgbm: bool = True) -> PipelineConfig:
    if fast:
        return PipelineConfig(
            vae=VAEConfig(epochs=5,  latent_dim=16, batch_size=512),
            mlp=MLPConfig(epochs=5,  batch_size=512),
            umap=UMAPConfig(n_neighbors=15),
            hdbscan=HDBSCANConfig(min_cluster_size=50, min_samples=10),
        )
    return PipelineConfig()


def train(cfg: PipelineConfig, classifier: str = "twostage", lgbm_trees: int = 500) -> tuple[InferencePipeline, dict, dict]:
    # ------------------------------------------------------------------
    # Instantiate all components (DI — nothing is hard-wired inside the pipeline)
    # ------------------------------------------------------------------
    static_extractor   = StaticFeatureExtractor()
    temporal_extractor = TemporalFeatureExtractor(cfg.temporal)
    feature_extractor  = CompositeFeatureExtractor([static_extractor, temporal_extractor])

    matrix_builder = TemporalMatrixBuilder()
    encoder    = BetaVAE(config=cfg.vae)
    reducer    = UMAPReducer(config=cfg.umap)
    clusterer  = HDBSCANClusterer(config=cfg.hdbscan)
    if classifier == "twostage":
        clf = TwoStageClassifier(n_estimators=lgbm_trees)
    elif classifier == "lgbm":
        clf = LGBMChurnClassifier(n_estimators=lgbm_trees)
    else:
        clf = MLPClassifier(config=cfg.mlp)
    print(f"Classifier: {classifier}")

    # ------------------------------------------------------------------
    # 80/20 stratified split for internal validation
    # (training pipeline receives only the 80% slice)
    # ------------------------------------------------------------------
    full_loader  = CSVDataLoader("data/traindata", prefix="train")
    full_data    = full_loader.load()
    all_users    = full_data["users"]
    train_users, val_users = train_test_split(
        all_users, test_size=0.2, stratify=all_users["churn_status"], random_state=42
    )
    train_uids = set(train_users["user_id"])
    val_uids   = set(val_users["user_id"])

    def _slice(data: dict, uids: set) -> dict:
        return {
            k: (v[v["user_id"].isin(uids)] if "user_id" in v.columns else v)
            for k, v in data.items()
        }

    train_data = _slice(full_data, train_uids)
    train_data["users"] = train_users
    val_data   = _slice(full_data, val_uids)
    val_data["users"]   = val_users

    class _DictLoader:
        def __init__(self, data): self._data = data
        def load(self): return self._data

    pipeline = TrainingPipeline(
        loader=_DictLoader(train_data),
        feature_extractor=feature_extractor,
        matrix_builder=matrix_builder,
        encoder=encoder,
        reducer=reducer,
        clusterer=clusterer,
        classifier=clf,
        config=cfg,
    )

    summary = pipeline.run()
    print(f"\nTraining summary: {summary['n_users']:,} users | "
          f"{summary['n_features']} features | "
          f"{summary['n_clusters']} clusters\n")

    # ------------------------------------------------------------------
    # Build inference pipeline from the same fitted components
    # ------------------------------------------------------------------
    inference = InferencePipeline(
        feature_extractor=feature_extractor,
        matrix_builder=matrix_builder,
        encoder=encoder,
        reducer=reducer,
        clusterer=clusterer,
        classifier=clf,
        flat_mean=summary["flat_mean"],
        flat_std=summary["flat_std"],
        feature_cols=summary["feature_cols"],
        scaler=summary["scaler"],
    )

    # ------------------------------------------------------------------
    # Threshold calibration for TwoStageClassifier
    # Run predict_batch once on val_data, then calibrate thresholds,
    # and return pre-computed preds so evaluate_split avoids a second pass.
    # ------------------------------------------------------------------
    val_preds: pd.DataFrame | None = None
    if isinstance(clf, TwoStageClassifier):
        print("Calibrating decision thresholds on validation set...")
        t_cal = time.time()
        val_preds = inference.predict_batch(val_data)
        proba_arr = val_preds[["p_not_churned", "p_vol_churn", "p_invol_churn"]].values
        y_arr = val_data["users"].set_index("user_id")["churn_status"].reindex(val_preds["user_id"]).values
        clf.calibrate(proba_arr, y_arr)
        print(f"Calibration done in {time.time()-t_cal:.1f}s")

        # Re-apply calibrated labels to pre-computed preds and index by user_id
        new_labels = clf.predict_labels(proba_arr)
        val_preds["predicted_label"] = new_labels
        val_preds = val_preds.set_index("user_id")

    return inference, summary, val_data, val_preds


def evaluate_split(
    inference: InferencePipeline,
    val_data: dict,
    val_labels: pd.Series,
    val_preds: pd.DataFrame | None = None,
) -> None:
    """Evaluate on a held-out validation slice of the training set."""
    print("=" * 60)
    print("EVALUATION — TRAIN VALIDATION SPLIT")
    print("=" * 60)
    _run_evaluation(inference, val_data, val_labels, preds=val_preds)


def evaluate(inference: InferencePipeline) -> None:
    print("=" * 60)
    print("EVALUATION ON TEST SET")
    print("=" * 60)

    test_loader = CSVDataLoader("data/testdata", prefix="test")
    test_data   = test_loader.load()

    test_users = test_data["users"].set_index("user_id")
    has_labels = "churn_status" in test_users.columns
    true_labels = test_users["churn_status"] if has_labels else None

    n_test = len(test_users)
    print(f"Running batch prediction on {n_test:,} test users...")
    t0 = time.time()
    preds = inference.predict_batch(test_data)
    elapsed = time.time() - t0
    print(f"Prediction time: {elapsed:.1f}s  ({len(preds)/elapsed:.0f} users/sec)\n")

    preds = preds.set_index("user_id")

    if not has_labels:
        print("Test set has no labels — skipping metric computation.")
    else:
        preds["true_label"] = true_labels
        _run_evaluation(inference, test_data, true_labels, preds=preds)

    out_path = "data/test_predictions.csv"
    preds.reset_index().to_csv(out_path, index=False)
    print(f"\nPredictions saved → {out_path}")


def _run_evaluation(
    inference: InferencePipeline,
    data: dict,
    true_labels: pd.Series,
    preds: pd.DataFrame | None = None,
) -> None:
    if preds is None:
        t0 = time.time()
        preds = inference.predict_batch(data).set_index("user_id")
        print(f"Prediction time: {time.time()-t0:.1f}s\n")

    preds = preds.copy()
    preds["true_label"] = true_labels
    labelled = preds.dropna(subset=["true_label"])

    if labelled.empty:
        print("No labelled rows found.")
        return

    y_true = labelled["true_label"].values
    y_pred = labelled["predicted_label"].values
    classes = ["not_churned", "vol_churn", "invol_churn"]

    # labels= forces sklearn to use our order instead of alphabetical sort
    print(classification_report(y_true, y_pred, labels=classes, target_names=classes, digits=3))

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro F1:  {macro_f1:.4f}")

    y_bin   = label_binarize(y_true, classes=classes)
    y_score = labelled[["p_not_churned", "p_vol_churn", "p_invol_churn"]].values

    print("\nPR-AUC (one-vs-rest):")
    for i, cls in enumerate(classes):
        ap = average_precision_score(y_bin[:, i], y_score[:, i])
        print(f"  {cls:<18} {ap:.4f}")
    mean_ap = average_precision_score(y_bin, y_score, average="macro")
    print(f"\n  Macro avg PR-AUC: {mean_ap:.4f}")

    print("\nCluster breakdown (top 10 by size):")
    cluster_summary = (
        labelled.groupby("cluster_name")
        .agg(
            n=("true_label", "count"),
            churn_rate=("true_label", lambda x: (x != "not_churned").mean()),
            vol_rate=("true_label",   lambda x: (x == "vol_churn").mean()),
            invol_rate=("true_label", lambda x: (x == "invol_churn").mean()),
            recommended_action=("recommended_action", "first"),
        )
        .sort_values("n", ascending=False)
        .head(10)
    )
    with pd.option_context("display.max_colwidth", 60, "display.float_format", "{:.3f}".format):
        print(cluster_summary.to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="Reduced epochs for quick smoke-testing")
    parser.add_argument("--classifier", choices=["twostage", "lgbm", "mlp"], default="twostage",
                        help="Classifier backend (default: twostage)")
    args = parser.parse_args()

    cfg = build_config(fast=args.fast)

    lgbm_trees = 100 if args.fast else 1000
    t0 = time.time()
    inference, summary, val_data, val_preds = train(cfg, classifier=args.classifier, lgbm_trees=lgbm_trees)

    # Evaluate on labelled validation split (val_preds already computed during calibration)
    val_labels = val_data["users"].set_index("user_id")["churn_status"]
    evaluate_split(inference, val_data, val_labels, val_preds=val_preds)

    # Save test-set predictions (no labels available)
    evaluate(inference)

    print(f"\nTotal wall time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
