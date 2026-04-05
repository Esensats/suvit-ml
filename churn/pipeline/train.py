"""
Training pipeline.

Wires all components together via constructor injection.
Every dependency is typed against a Protocol — swap any component
(e.g. BetaVAE → a different encoder) without changing this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from churn.config import PipelineConfig
from churn.protocols import (
    ChurnClassifier,
    Clusterer,
    DataLoader,
    DimensionalityReducer,
    FeatureExtractor,
    TemporalEncoder,
    TemporalMatrixBuilder,
)


class TrainingPipeline:
    """
    Orchestrates the full training sequence:

      1. Load raw data
      2. Extract static + temporal scalar features
      3. Build per-user daily event matrices
      4. Fit β-VAE → μ, σ embeddings
      5. Concatenate features + embeddings → full feature matrix
      6. Fit UMAP reducer
      7. Fit HDBSCAN clusterer (with profiles built from labelled data)
      8. Fit MLP classifier
      9. Serialise all artefacts to disk

    All components are injected — none are instantiated here.
    """

    def __init__(
        self,
        loader: DataLoader,
        feature_extractor: FeatureExtractor,
        matrix_builder: TemporalMatrixBuilder,
        encoder: TemporalEncoder,
        reducer: DimensionalityReducer,
        clusterer: Clusterer,
        classifier: ChurnClassifier,
        config: PipelineConfig | None = None,
    ) -> None:
        self._loader    = loader
        self._features  = feature_extractor
        self._builder   = matrix_builder
        self._encoder   = encoder
        self._reducer   = reducer
        self._clusterer = clusterer
        self._classifier = classifier
        self._cfg       = config or PipelineConfig()

    def run(self) -> dict[str, object]:
        """
        Execute the full training run.
        Returns a summary dict with artefact paths and basic metrics.
        """
        artifacts = Path(self._cfg.artifacts_dir)
        artifacts.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # 1. Load
        # ------------------------------------------------------------------
        print("Loading data...")
        data = self._loader.load()
        labels: pd.Series = data["users"].set_index("user_id")["churn_status"]

        # ------------------------------------------------------------------
        # 2. Static + temporal scalar features
        # ------------------------------------------------------------------
        print("Extracting static and temporal scalar features...")
        feat_df = self._features.fit_transform(data, labels)
        feat_df = feat_df.drop_duplicates(subset="user_id").set_index("user_id")

        # ------------------------------------------------------------------
        # 3. Daily event matrices
        # ------------------------------------------------------------------
        print("Building temporal matrices...")
        matrices, uid_order = self._builder.fit(data).transform(data)
        # Align feat_df rows to uid_order
        feat_df = feat_df.reindex(uid_order)

        # ------------------------------------------------------------------
        # 4. Fit VAE
        # ------------------------------------------------------------------
        flat = matrices.reshape(len(uid_order), -1)   # (N, 14*12)
        # Normalise per-feature across users
        flat_mean = flat.mean(axis=0, keepdims=True)
        flat_std  = flat.std(axis=0, keepdims=True) + 1e-8
        flat_norm = (flat - flat_mean) / flat_std

        print(f"Fitting β-VAE on matrix shape {flat_norm.shape}...")
        self._encoder.fit(flat_norm)

        mu, sigma = self._encoder.encode(flat_norm)
        embed_cols_mu    = [f"vae_mu_{i}"    for i in range(mu.shape[1])]
        embed_cols_sigma = [f"vae_sigma_{i}" for i in range(sigma.shape[1])]
        embed_df = pd.DataFrame(
            np.concatenate([mu, sigma], axis=1),
            index=uid_order,
            columns=embed_cols_mu + embed_cols_sigma,
        )

        # ------------------------------------------------------------------
        # 5. Full feature matrix
        # ------------------------------------------------------------------
        full_df = feat_df.join(embed_df, how="left").fillna(0)
        X_raw = full_df.select_dtypes(include=np.number).values.astype(np.float32)
        y     = labels.reindex(uid_order).values

        # ------------------------------------------------------------------
        # 6. Normalise features
        # Features span very different scales (total_credits ~1e4, flags 0/1,
        # VAE embeddings ~N(0,1)).  StandardScaler makes gradient-based models
        # and distance metrics (UMAP, HDBSCAN) behave correctly.
        # ------------------------------------------------------------------
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw).astype(np.float32)

        # ------------------------------------------------------------------
        # 7. UMAP
        # ------------------------------------------------------------------
        print("Fitting UMAP reducer...")
        reduced = self._reducer.fit(X).transform(X)

        # ------------------------------------------------------------------
        # 8. HDBSCAN — pass feature_df with labels for profiling
        # ------------------------------------------------------------------
        print("Fitting HDBSCAN clusterer...")
        profile_df = full_df.copy()
        profile_df["churn_status"] = labels.reindex(uid_order).values
        self._clusterer.fit(reduced, feature_df=profile_df)

        # ------------------------------------------------------------------
        # 9. Classifier
        # ------------------------------------------------------------------
        print("Fitting classifier...")
        self._classifier.fit(X, y)

        # ------------------------------------------------------------------
        # 9. Serialise artefacts
        # ------------------------------------------------------------------
        print("Saving artefacts...")
        self._encoder.save(artifacts / "vae")
        self._reducer.save(artifacts / "umap.joblib")
        self._clusterer.save(artifacts / "hdbscan.joblib")
        # Save under a name matching the classifier type so from_artifacts can detect it
        from churn.classification.ensemble import EnsembleTwoStageClassifier
        from churn.classification.lgbm import LGBMChurnClassifier
        from churn.classification.twostage import TwoStageClassifier
        if isinstance(self._classifier, EnsembleTwoStageClassifier):
            clf_dir = "ensemble"
        elif isinstance(self._classifier, TwoStageClassifier):
            clf_dir = "twostage"
        elif isinstance(self._classifier, LGBMChurnClassifier):
            clf_dir = "lgbm"
        else:
            clf_dir = "mlp"
        self._classifier.save(artifacts / clf_dir)

        joblib.dump(scaler, artifacts / "scaler.joblib")

        # Save feature extractor if it supports serialisation
        if hasattr(self._features, "save"):
            self._features.save(artifacts / "feature_extractor.joblib")

        # Save normalisation stats for inference
        norm_stats = {"mean": flat_mean.tolist(), "std": flat_std.tolist()}
        (artifacts / "norm_stats.json").write_text(json.dumps(norm_stats))

        # Save feature column order for inference
        feature_cols = full_df.select_dtypes(include=np.number).columns.tolist()
        (artifacts / "feature_cols.json").write_text(json.dumps(feature_cols))

        # Save VAE input dimensions
        (artifacts / "dims.json").write_text(json.dumps({
            "flat_dim": int(flat.shape[1]),
            "input_dim": int(X.shape[1]),
        }))

        cluster_profiles = self._clusterer.profiles()
        profiles_json = {
            str(k): v.model_dump(mode="json")
            for k, v in cluster_profiles.items()
        }
        (artifacts / "cluster_profiles.json").write_text(json.dumps(profiles_json, indent=2))

        print(f"Training complete. Artefacts saved to {artifacts}/")
        return {
            "n_users":       len(uid_order),
            "n_features":    X.shape[1],
            "n_clusters":    len(cluster_profiles),
            "artifacts_dir": str(artifacts),
            # Exposed directly so callers can build InferencePipeline without re-reading disk
            "flat_mean":     flat_mean,
            "flat_std":      flat_std,
            "feature_cols":  feature_cols,
            "scaler":        scaler,
        }
