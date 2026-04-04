"""UMAP dimensionality reducer. Thin wrapper that implements DimensionalityReducer."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import umap

from churn.config import UMAPConfig


class UMAPReducer:
    """Reduces the combined embedding (static + VAE latent) to 2-D for clustering."""

    def __init__(self, config: UMAPConfig | None = None) -> None:
        self._cfg   = config or UMAPConfig()
        self._model: umap.UMAP | None = None

    def fit(self, X: np.ndarray) -> UMAPReducer:
        self._model = umap.UMAP(
            n_components=self._cfg.n_components,
            n_neighbors=self._cfg.n_neighbors,
            min_dist=self._cfg.min_dist,
            metric=self._cfg.metric,
            random_state=self._cfg.random_state,
        )
        self._model.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None, "Call fit() first"
        return self._model.transform(X)

    def save(self, path: str | Path) -> None:
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str | Path) -> UMAPReducer:
        obj = cls.__new__(cls)
        obj._cfg   = UMAPConfig()
        obj._model = joblib.load(path)
        return obj
