"""
Post-hoc OOT recalibration.

Refits the feature extractor on ALL training data, then calibrates
the ensemble thresholds using November (OOT) users as a proxy for
the test distribution. No model retraining.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report

from churn.config import PipelineConfig
from churn.features.composite import CompositeFeatureExtractor
from churn.features.static import StaticFeatureExtractor
from churn.features.temporal import TemporalFeatureExtractor, TemporalMatrixBuilder
from churn.loaders.csv import CSVDataLoader
from churn.encoding.vae import BetaVAE
from churn.reduction.umap import UMAPReducer
from churn.clustering.hdbscan import HDBSCANClusterer
from churn.pipeline.inference import InferencePipeline
from churn.classification.ensemble import EnsembleTwoStageClassifier


def main() -> None:
    t0 = time.time()
    cfg = PipelineConfig()

    # ------------------------------------------------------------------
    # 1. Load ALL training data and refit feature extractor
    # ------------------------------------------------------------------
    print("Loading training data...")
    loader = CSVDataLoader("data/traindata", prefix="train")
    full_data = loader.load()
    all_users = full_data["users"]

    print("Refitting feature extractor on all training data...")
    static_extractor   = StaticFeatureExtractor()
    temporal_extractor = TemporalFeatureExtractor(cfg.temporal)
    feature_extractor  = CompositeFeatureExtractor([static_extractor, temporal_extractor])
    feature_extractor.fit(full_data, all_users.set_index("user_id")["churn_status"])
    print(f"  Done in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 2. Slice November users as OOT proxy
    # ------------------------------------------------------------------
    props = full_data["properties"]
    dates = pd.to_datetime(props["subscription_start_date"], utc=True, errors="coerce")
    nov_uids = set(props[dates.dt.month == 11]["user_id"])
    print(f"November OOT users: {len(nov_uids)}")

    def _slice(data: dict, uids: set) -> dict:
        return {
            k: (v[v["user_id"].isin(uids)] if "user_id" in v.columns else v)
            for k, v in data.items()
        }

    oot_data = _slice(full_data, nov_uids)
    oot_data["users"] = all_users[all_users["user_id"].isin(nov_uids)]
    y_oot = oot_data["users"].set_index("user_id")["churn_status"].values
    print(f"OOT class distribution:")
    for cls, n in zip(*np.unique(y_oot, return_counts=True)):
        print(f"  {cls}: {n} ({n/len(y_oot):.3f})")

    # ------------------------------------------------------------------
    # 3. Compute features for OOT users
    # ------------------------------------------------------------------
    print("\nComputing features for OOT November users...")
    t1 = time.time()

    feat_df = feature_extractor.transform(oot_data)
    feat_df = feat_df.drop_duplicates(subset="user_id").set_index("user_id")

    matrix_builder = TemporalMatrixBuilder()
    matrices, uid_order = matrix_builder.transform(oot_data)
    feat_df = feat_df.reindex(uid_order)

    # Load saved norm stats
    norm = json.loads(Path("artifacts/norm_stats.json").read_text())
    flat_mean = np.array(norm["mean"], dtype=np.float32)
    flat_std  = np.array(norm["std"],  dtype=np.float32)

    flat = matrices.reshape(len(uid_order), -1).astype(np.float32)
    flat_norm = (flat - flat_mean) / flat_std

    # Load saved VAE and encode
    vae = BetaVAE.load(Path("artifacts/vae"))
    mu, sigma = vae.encode(flat_norm)

    embed_df = pd.DataFrame(
        np.concatenate([mu, sigma], axis=1),
        index=uid_order,
        columns=[f"vae_mu_{i}" for i in range(mu.shape[1])] +
                [f"vae_sigma_{i}" for i in range(sigma.shape[1])]
    )

    feature_cols = json.loads(Path("artifacts/feature_cols.json").read_text())
    full_df = feat_df.join(embed_df, how="left").fillna(0)
    for col in feature_cols:
        if col not in full_df.columns:
            full_df[col] = 0.0
    full_df = full_df.reindex(columns=feature_cols, fill_value=0)

    X_raw = full_df.values.astype(np.float32)
    scaler = joblib.load("artifacts/scaler.joblib")
    X_oot = scaler.transform(X_raw).astype(np.float32)
    y_oot_ordered = all_users.set_index("user_id")["churn_status"].reindex(uid_order).values
    print(f"  Features computed in {time.time()-t1:.1f}s | shape: {X_oot.shape}")

    # ------------------------------------------------------------------
    # 4. Get probabilities from existing ensemble
    # ------------------------------------------------------------------
    print("\nGetting ensemble probabilities for OOT users...")
    ens = EnsembleTwoStageClassifier.load(Path("artifacts/ensemble"))
    proba_oot = ens.predict_proba(X_oot)

    print(f"OOT probability stats:")
    print(f"  p_not mean={proba_oot[:,0].mean():.3f}, p_vol mean={proba_oot[:,1].mean():.3f}, p_inv mean={proba_oot[:,2].mean():.3f}")

    p_churned = proba_oot[:,1] + proba_oot[:,2]
    print(f"  p_churned > 0.5: {(p_churned > 0.5).sum()} / {len(p_churned)}")

    # ------------------------------------------------------------------
    # 5. Recalibrate thresholds on OOT val
    # ------------------------------------------------------------------
    print("\nRecalibrating thresholds on OOT November val...")
    ens.calibrate(proba_oot, y_oot_ordered)
    print(f"  New thresholds: t_churn={ens._t_churn:.3f}, t_vol={ens._t_vol:.3f}")

    new_labels = ens.predict_labels(proba_oot)
    wf1 = f1_score(y_oot_ordered, new_labels, average="weighted")
    mf1 = f1_score(y_oot_ordered, new_labels, average="macro")
    print(f"  OOT Weighted F1: {wf1:.4f}  Macro F1: {mf1:.4f}")
    classes = ["not_churned", "vol_churn", "invol_churn"]
    print(classification_report(y_oot_ordered, new_labels, labels=classes, target_names=classes, digits=3))

    # ------------------------------------------------------------------
    # 6. Save recalibrated ensemble
    # ------------------------------------------------------------------
    ens.save(Path("artifacts/ensemble"))
    print("Saved recalibrated ensemble to artifacts/ensemble/")

    # ------------------------------------------------------------------
    # 7. Re-run test predictions with recalibrated thresholds
    # ------------------------------------------------------------------
    print("\nGenerating new test predictions...")
    t2 = time.time()
    test_loader = CSVDataLoader("data/testdata", prefix="test")
    test_data = test_loader.load()

    inference = InferencePipeline(
        feature_extractor=feature_extractor,
        matrix_builder=matrix_builder,
        encoder=vae,
        reducer=UMAPReducer.load("artifacts/umap.joblib"),
        clusterer=HDBSCANClusterer.load("artifacts/hdbscan.joblib"),
        classifier=ens,
        flat_mean=flat_mean,
        flat_std=flat_std,
        feature_cols=feature_cols,
        scaler=scaler,
    )

    preds = inference.predict_batch(test_data)
    print(f"  Prediction done in {time.time()-t2:.1f}s")
    print(f"\nNew test predictions distribution:")
    print(preds["predicted_label"].value_counts())
    print(preds["predicted_label"].value_counts(normalize=True).round(3))

    preds.to_csv("data/test_predictions.csv", index=False)
    print(f"\nSaved to data/test_predictions.csv")

    # Compare with Slava
    try:
        slava = pd.read_csv("data/slava_submission.csv")
        merged = preds[["user_id","predicted_label"]].merge(slava, on="user_id")
        merged = merged.rename(columns={"churn_status":"slava"})
        agreement = (merged["predicted_label"] == merged["slava"]).mean()
        print(f"\nAgreement with Slava: {agreement:.4f}")
        print(pd.crosstab(merged["predicted_label"], merged["slava"]))
    except Exception as e:
        print(f"Could not compare with Slava: {e}")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
