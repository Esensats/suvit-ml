"""
Inference pipeline.

Accepts a UserEvent (the event-driven entry point) and returns a ChurnPrediction.
All fitted components are loaded from artefacts and injected via constructor —
the pipeline itself is stateless after __init__ and safe to share across threads.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from churn.domain import ChurnLabel, ChurnPrediction, UserEvent
from churn.protocols import (
    ChurnClassifier,
    Clusterer,
    DimensionalityReducer,
    FeatureExtractor,
    TemporalEncoder,
    TemporalMatrixBuilder,
)


class UserEventAdapter:
    """
    Converts a single UserEvent into the RawData dict format that
    all FeatureExtractors and the TemporalMatrixBuilder expect.

    This is the only place that knows about both domain.UserEvent
    and the internal RawData schema — a single adaptation boundary.
    """

    def adapt(self, event: UserEvent) -> dict[str, pd.DataFrame]:
        from churn.protocols import RawData
        users = pd.DataFrame([{"user_id": event.user_id}])

        props = pd.DataFrame([{
            "user_id":                 event.user_id,
            **event.properties.model_dump(),
        }])

        quiz_row = {"user_id": event.user_id}
        if event.quiz:
            quiz_row.update(event.quiz.model_dump())
        quiz = pd.DataFrame([quiz_row])

        purchases = pd.DataFrame([
            {"user_id": event.user_id, **p.model_dump()}
            for p in event.purchases
        ]) if event.purchases else pd.DataFrame(columns=["user_id"])

        transactions = pd.DataFrame([
            {"user_id": event.user_id, **t.model_dump()}
            for t in event.transactions
        ]) if event.transactions else pd.DataFrame(columns=["user_id"])

        generations = pd.DataFrame([
            {"user_id": event.user_id, **g.model_dump()}
            for g in event.generations
        ]) if event.generations else pd.DataFrame(columns=["user_id"])

        return {
            "users":        users,
            "properties":   props,
            "quiz":         quiz,
            "purchases":    purchases,
            "transactions": transactions,
            "generations":  generations,
        }


class InferencePipeline:
    """
    Event-driven inference pipeline.

    Exposes a single `predict(event)` method.
    All components are injected and must already be fitted.
    """

    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        matrix_builder: TemporalMatrixBuilder,
        encoder: TemporalEncoder,
        reducer: DimensionalityReducer,
        clusterer: Clusterer,
        classifier: ChurnClassifier,
        flat_mean: np.ndarray,
        flat_std:  np.ndarray,
        feature_cols: list[str],
        scaler: StandardScaler | None = None,
        adapter: UserEventAdapter | None = None,
    ) -> None:
        self._features    = feature_extractor
        self._builder     = matrix_builder
        self._encoder     = encoder
        self._reducer     = reducer
        self._clusterer   = clusterer
        self._classifier  = classifier
        self._flat_mean    = flat_mean
        self._flat_std     = flat_std
        self._feature_cols = feature_cols
        self._scaler       = scaler
        self._adapter      = adapter or UserEventAdapter()

    def predict(self, event: UserEvent) -> ChurnPrediction:
        data = self._adapter.adapt(event)

        # Static + temporal scalar features
        feat_df = self._features.transform(data)
        feat_df = feat_df.drop_duplicates(subset="user_id").set_index("user_id")

        # Temporal matrices → VAE embedding
        matrices, _ = self._builder.transform(data)
        flat = matrices.reshape(1, -1).astype(np.float32)
        flat_norm = (flat - self._flat_mean) / self._flat_std
        mu, sigma = self._encoder.encode(flat_norm)

        embed_df = pd.DataFrame(
            np.concatenate([mu, sigma], axis=1),
            index=[event.user_id],
            columns=(
                [f"vae_mu_{i}" for i in range(mu.shape[1])] +
                [f"vae_sigma_{i}" for i in range(sigma.shape[1])]
            ),
        )

        # Align to training feature columns
        full_df = feat_df.join(embed_df, how="left").fillna(0)
        for col in self._feature_cols:
            if col not in full_df.columns:
                full_df[col] = 0.0
        full_df = full_df.reindex(columns=self._feature_cols, fill_value=0)

        X = full_df.values.astype(np.float32)
        if self._scaler is not None:
            X = self._scaler.transform(X).astype(np.float32)

        # Classify
        proba = self._classifier.predict_proba(X)   # (1, 3)
        label_proba = {
            ChurnLabel.NOT_CHURNED: float(proba[0, 0]),
            ChurnLabel.VOL_CHURN:   float(proba[0, 1]),
            ChurnLabel.INVOL_CHURN: float(proba[0, 2]),
        }
        if hasattr(self._classifier, "predict_labels"):
            predicted_label = ChurnLabel(self._classifier.predict_labels(proba)[0])
        else:
            predicted_label = max(label_proba, key=lambda k: label_proba[k])
        churn_prob = 1.0 - label_proba[ChurnLabel.NOT_CHURNED]

        # Cluster assignment
        reduced = self._reducer.transform(X)
        cluster_id = int(self._clusterer.predict(reduced)[0])
        cluster_profiles = self._clusterer.profiles()
        profile = cluster_profiles.get(cluster_id)
        cluster_name   = profile.name            if profile else f"Cluster {cluster_id}"
        cluster_desc   = profile.description     if profile else "Unassigned"
        action         = profile.recommended_action if profile else "No recommendation available."

        return ChurnPrediction(
            user_id=event.user_id,
            churn_probability=round(churn_prob, 4),
            predicted_label=predicted_label,
            label_probabilities=label_proba,
            cluster_id=cluster_id,
            cluster_name=cluster_name,
            cluster_description=cluster_desc,
            recommended_action=action,
            embedding=mu[0].tolist(),
        )

    def compute_features(self, data: dict[str, pd.DataFrame]) -> tuple[np.ndarray, list[str]]:
        """
        Return the scaled feature matrix (X) and uid_order for a RawData dict.
        Used by hyperparameter tuning to avoid re-running VAE/UMAP per trial.
        """
        feat_df = self._features.transform(data)
        feat_df = feat_df.drop_duplicates(subset="user_id").set_index("user_id")

        matrices, uid_order = self._builder.transform(data)
        feat_df = feat_df.reindex(uid_order)

        flat = matrices.reshape(len(uid_order), -1).astype(np.float32)
        flat_norm = (flat - self._flat_mean) / self._flat_std
        mu, sigma = self._encoder.encode(flat_norm)

        embed_df = pd.DataFrame(
            np.concatenate([mu, sigma], axis=1),
            index=uid_order,
            columns=(
                [f"vae_mu_{i}"    for i in range(mu.shape[1])] +
                [f"vae_sigma_{i}" for i in range(sigma.shape[1])]
            ),
        )

        full_df = feat_df.join(embed_df, how="left").fillna(0)
        for col in self._feature_cols:
            if col not in full_df.columns:
                full_df[col] = 0.0
        full_df = full_df.reindex(columns=self._feature_cols, fill_value=0)

        X = full_df.values.astype(np.float32)
        if self._scaler is not None:
            X = self._scaler.transform(X).astype(np.float32)
        return X, uid_order

    def predict_batch(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Batch equivalent of predict() — processes a full RawData dict at once.
        Returns a DataFrame with one row per user and columns:
          user_id, churn_probability, predicted_label, cluster_id,
          cluster_name, recommended_action, vae_mu_* (embedding columns).
        """
        from churn.protocols import RawData

        user_ids = data["users"]["user_id"].tolist()

        feat_df = self._features.transform(data)
        feat_df = feat_df.drop_duplicates(subset="user_id").set_index("user_id")

        matrices, uid_order = self._builder.transform(data)
        feat_df = feat_df.reindex(uid_order)

        flat = matrices.reshape(len(uid_order), -1).astype(np.float32)
        flat_norm = (flat - self._flat_mean) / self._flat_std
        mu, sigma = self._encoder.encode(flat_norm)

        embed_df = pd.DataFrame(
            np.concatenate([mu, sigma], axis=1),
            index=uid_order,
            columns=(
                [f"vae_mu_{i}"    for i in range(mu.shape[1])] +
                [f"vae_sigma_{i}" for i in range(sigma.shape[1])]
            ),
        )

        full_df = feat_df.join(embed_df, how="left").fillna(0)
        for col in self._feature_cols:
            if col not in full_df.columns:
                full_df[col] = 0.0
        full_df = full_df.reindex(columns=self._feature_cols, fill_value=0)

        X = full_df.values.astype(np.float32)
        if self._scaler is not None:
            X = self._scaler.transform(X).astype(np.float32)

        proba   = self._classifier.predict_proba(X)        # (N, 3)
        reduced = self._reducer.transform(X)
        cluster_labels = self._clusterer.predict(reduced)
        profiles = self._clusterer.profiles()

        # Use calibrated thresholds if available, else argmax
        if hasattr(self._classifier, "predict_labels"):
            label_strs = self._classifier.predict_labels(proba)   # (N,) str
        else:
            label_names = [ChurnLabel.NOT_CHURNED, ChurnLabel.VOL_CHURN, ChurnLabel.INVOL_CHURN]
            label_strs = [label_names[int(p.argmax())].value for p in proba]

        records = []
        for i, uid in enumerate(uid_order):
            p = proba[i]
            predicted_label = ChurnLabel(label_strs[i])
            churn_prob = 1.0 - float(p[0])
            cid = int(cluster_labels[i])
            profile = profiles.get(cid)

            row: dict = {
                "user_id":            uid,
                "churn_probability":  round(churn_prob, 4),
                "predicted_label":    predicted_label.value,
                "p_not_churned":      round(float(p[0]), 4),
                "p_vol_churn":        round(float(p[1]), 4),
                "p_invol_churn":      round(float(p[2]), 4),
                "cluster_id":         cid,
                "cluster_name":       profile.name            if profile else f"Cluster {cid}",
                "recommended_action": profile.recommended_action if profile else "",
            }
            # Append VAE μ as embedding columns
            for j, v in enumerate(mu[i].tolist()):
                row[f"vae_mu_{j}"] = round(v, 5)
            records.append(row)

        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Factory: load all artefacts from disk
    # ------------------------------------------------------------------

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: str | Path,
        feature_extractor: FeatureExtractor,
        matrix_builder: TemporalMatrixBuilder,
    ) -> InferencePipeline:
        """
        Convenience factory that loads all serialised components from an
        artefacts directory produced by TrainingPipeline.run().

        The feature_extractor and matrix_builder must be re-fitted or
        loaded separately since they may carry sklearn state.
        """
        from churn.classification.mlp import MLPClassifier
        from churn.clustering.hdbscan import HDBSCANClusterer
        from churn.encoding.vae import BetaVAE
        from churn.reduction.umap import UMAPReducer

        arts = Path(artifacts_dir)

        norm    = json.loads((arts / "norm_stats.json").read_text())
        f_cols  = json.loads((arts / "feature_cols.json").read_text())

        flat_mean = np.array(norm["mean"], dtype=np.float32)
        flat_std  = np.array(norm["std"],  dtype=np.float32)

        import joblib as _joblib
        vae        = BetaVAE.load(arts / "vae")
        reducer    = UMAPReducer.load(arts / "umap.joblib")
        clusterer  = HDBSCANClusterer.load(arts / "hdbscan.joblib")
        scaler     = _joblib.load(arts / "scaler.joblib") if (arts / "scaler.joblib").exists() else None

        # Detect classifier type from saved directory
        ensemble_path = arts / "ensemble"
        twostage_path = arts / "twostage"
        lgbm_path     = arts / "lgbm"
        mlp_path      = arts / "mlp"
        if ensemble_path.exists():
            from churn.classification.ensemble import EnsembleTwoStageClassifier
            classifier = EnsembleTwoStageClassifier.load(ensemble_path)
        elif twostage_path.exists():
            from churn.classification.twostage import TwoStageClassifier
            classifier = TwoStageClassifier.load(twostage_path)
        elif lgbm_path.exists():
            from churn.classification.lgbm import LGBMChurnClassifier
            classifier = LGBMChurnClassifier.load(lgbm_path)
        else:
            classifier = MLPClassifier.load(mlp_path)

        return cls(
            feature_extractor=feature_extractor,
            matrix_builder=matrix_builder,
            encoder=vae,
            reducer=reducer,
            clusterer=clusterer,
            classifier=classifier,
            flat_mean=flat_mean,
            flat_std=flat_std,
            feature_cols=f_cols,
            scaler=scaler,
        )
