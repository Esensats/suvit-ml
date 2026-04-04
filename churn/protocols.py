"""
Protocol interfaces for every pipeline stage.

All components depend on these abstractions, never on concrete implementations.
Constructor injection is used throughout — no DI framework needed.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

# The internal data contract: one DataFrame per source table, keyed by table name.
# Both batch (training) and single-user (inference) paths normalise to this shape.
RawData = dict[str, pd.DataFrame]


@runtime_checkable
class DataLoader(Protocol):
    """Loads raw source tables into a RawData mapping."""

    def load(self) -> RawData: ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """
    Transforms RawData into a per-user feature DataFrame.

    Follows the sklearn fit/transform convention so extractors are composable
    and can be wrapped by CompositeFeatureExtractor.
    The output DataFrame must contain a `user_id` column.
    """

    def fit(self, data: RawData, labels: pd.Series | None = None) -> FeatureExtractor: ...
    def transform(self, data: RawData) -> pd.DataFrame: ...

    def fit_transform(self, data: RawData, labels: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(data, labels).transform(data)


@runtime_checkable
class TemporalMatrixBuilder(Protocol):
    """
    Builds a 3-D array of shape (N_users, N_days, N_features) from raw event tables.

    Returned alongside an ordered list of user_ids so the array rows can be
    matched back to users downstream.
    """

    def fit(self, data: RawData) -> TemporalMatrixBuilder: ...

    def transform(self, data: RawData) -> tuple[np.ndarray, list[str]]:
        """Returns (matrix, user_ids) where matrix[i] is the 14×k daily matrix for user_ids[i]."""
        ...


@runtime_checkable
class TemporalEncoder(Protocol):
    """
    β-VAE: encodes a batch of temporal matrices into latent (μ, σ) pairs.

    Both μ and σ are exposed as features — σ captures behavioural uncertainty
    which correlates with churn risk.
    """

    def fit(self, X: np.ndarray) -> TemporalEncoder: ...

    def encode(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (mu, sigma), each of shape (N, latent_dim)."""
        ...

    def decode(self, z: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class DimensionalityReducer(Protocol):
    """Reduces a high-dimensional embedding to a lower-dimensional space (e.g. UMAP → 2D)."""

    def fit(self, X: np.ndarray) -> DimensionalityReducer: ...
    def transform(self, X: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Clusterer(Protocol):
    """
    Clusters users in the reduced embedding space and builds per-cluster profiles.

    Cluster profiles drive the explanation and intervention logic — each cluster
    maps to a named segment with a recommended action.
    """

    def fit(self, X: np.ndarray, feature_df: pd.DataFrame | None = None) -> Clusterer: ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns cluster label per sample (-1 = noise/outlier)."""
        ...

    def profiles(self) -> dict[int, "ClusterProfile"]: ...


@runtime_checkable
class ChurnClassifier(Protocol):
    """
    Predicts churn probability and type from the combined feature vector.

    Input X is the concatenation of static features and VAE latent vectors (μ, σ).
    Output probabilities follow the column order defined in domain.ChurnLabel.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> ChurnClassifier: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (N, 3) probability matrix: [not_churned, vol_churn, invol_churn]."""
        ...
