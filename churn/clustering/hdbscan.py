"""
HDBSCAN clusterer with automatic cluster profiling.

After fitting, `profiles()` returns a dict of ClusterProfile objects.
Each profile includes dominant churn type, top distinguishing features,
and a recommended action — this is the explanation layer.

Cluster assignment for new users uses HDBSCAN's `approximate_predict`,
which is fast and works on the already-reduced 2-D UMAP space.
"""

from __future__ import annotations

from pathlib import Path

import hdbscan
import joblib
import numpy as np
import pandas as pd

from churn.config import HDBSCANConfig
from churn.domain import ChurnLabel, ClusterProfile


_INTERVENTION_MAP: dict[ChurnLabel, str] = {
    ChurnLabel.NOT_CHURNED:  "Monitor — no immediate action needed.",
    ChurnLabel.VOL_CHURN:    "Trigger retention offer: discount or free credits.",
    ChurnLabel.INVOL_CHURN:  "Trigger payment retry flow; prompt card update.",
}

_CLUSTER_NAME_TEMPLATES: dict[ChurnLabel, list[str]] = {
    ChurnLabel.NOT_CHURNED:  ["Power Users", "Steady Engagers", "Active Explorers"],
    ChurnLabel.VOL_CHURN:    ["Early Dropouts", "Cost-Sensitive Users", "Low Engagement"],
    ChurnLabel.INVOL_CHURN:  ["Payment Strugglers", "Card Friction", "Region Switchers"],
}


class HDBSCANClusterer:
    """
    Clusters users in the UMAP-reduced space and builds interpretable profiles.

    Injected feature_df (with churn labels) is used only during profiling —
    it never influences the clustering geometry.
    """

    def __init__(self, config: HDBSCANConfig | None = None) -> None:
        self._cfg      = config or HDBSCANConfig()
        self._model:   hdbscan.HDBSCAN | None = None
        self._profiles: dict[int, ClusterProfile] = {}

    # ------------------------------------------------------------------
    # Clusterer protocol
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        feature_df: pd.DataFrame | None = None,
    ) -> HDBSCANClusterer:
        self._model = hdbscan.HDBSCAN(
            min_cluster_size=self._cfg.min_cluster_size,
            min_samples=self._cfg.min_samples,
            metric=self._cfg.metric,
            cluster_selection_method=self._cfg.cluster_selection_method,
            prediction_data=True,   # required for approximate_predict
        )
        labels = self._model.fit_predict(X)

        if feature_df is not None:
            self._profiles = self._build_profiles(labels, feature_df)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None, "Call fit() first"
        labels, _ = hdbscan.approximate_predict(self._model, X)
        return labels

    def profiles(self) -> dict[int, ClusterProfile]:
        return self._profiles

    def save(self, path: str | Path) -> None:
        joblib.dump({"model": self._model, "profiles": self._profiles}, path)

    @classmethod
    def load(cls, path: str | Path) -> HDBSCANClusterer:
        obj = cls.__new__(cls)
        obj._cfg = HDBSCANConfig()
        data = joblib.load(path)
        obj._model    = data["model"]
        obj._profiles = data["profiles"]
        return obj

    # ------------------------------------------------------------------
    # Profile building
    # ------------------------------------------------------------------

    @staticmethod
    def _build_profiles(
        labels: np.ndarray,
        feature_df: pd.DataFrame,
    ) -> dict[int, ClusterProfile]:
        """
        For every cluster (excluding noise label -1):
          - compute churn rate and dominant type
          - find top-3 features that distinguish this cluster from the rest
          - assign a human-readable name and recommended action
        """
        df = feature_df.copy()
        df["_cluster"] = labels

        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        # Remove bookkeeping columns
        num_cols = [c for c in num_cols if c not in ("_cluster",)]

        profiles: dict[int, ClusterProfile] = {}

        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue

            mask    = df["_cluster"] == cluster_id
            cluster = df[mask]
            rest    = df[~mask]

            # Churn distribution
            churn_counts: dict[str, int] = {}
            if "churn_status" in df.columns:
                churn_counts = cluster["churn_status"].value_counts().to_dict()

            total = len(cluster)
            churned = sum(v for k, v in churn_counts.items() if k != ChurnLabel.NOT_CHURNED)
            churn_rate = churned / total if total > 0 else 0.0

            dominant_raw = (
                cluster["churn_status"].mode()[0]
                if "churn_status" in cluster.columns and not cluster.empty
                else ChurnLabel.NOT_CHURNED
            )
            try:
                dominant = ChurnLabel(dominant_raw)
            except ValueError:
                dominant = ChurnLabel.NOT_CHURNED

            # Top distinguishing features: largest mean difference vs rest
            top_features: dict[str, float] = {}
            if num_cols and len(rest) > 0:
                diffs = {
                    col: float(cluster[col].mean() - rest[col].mean())
                    for col in num_cols
                    if col in cluster.columns
                }
                top_features = dict(
                    sorted(diffs.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                )

            # Name: pick from template based on cluster index
            templates = _CLUSTER_NAME_TEMPLATES[dominant]
            name = templates[cluster_id % len(templates)]

            # Description: summarise top distinguishing features
            if top_features:
                top_key = max(top_features, key=lambda k: abs(top_features[k]))
                direction = "high" if top_features[top_key] > 0 else "low"
                description = f"Cluster characterised by {direction} {top_key}."
            else:
                description = f"Cluster {cluster_id}."

            profiles[cluster_id] = ClusterProfile(
                cluster_id=cluster_id,
                name=name,
                size=total,
                churn_rate=round(churn_rate, 3),
                dominant_churn_type=dominant,
                top_features=top_features,
                description=description,
                recommended_action=_INTERVENTION_MAP[dominant],
            )

        return profiles
