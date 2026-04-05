"""
LightGBM churn classifier.

Drop-in replacement for MLPClassifier — implements the same ChurnClassifier protocol.
Tree models handle heterogeneous feature scales and weak/noisy signals better than MLPs,
making them a strong default for this dataset.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from churn.domain import ChurnLabel


_CLASSES = [ChurnLabel.NOT_CHURNED, ChurnLabel.VOL_CHURN, ChurnLabel.INVOL_CHURN]


class LGBMChurnClassifier:

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        class_weight: str | None = "balanced",
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
    ) -> None:
        self._params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        self._model: LGBMClassifier | None = None

    # ------------------------------------------------------------------
    # ChurnClassifier protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> LGBMChurnClassifier:
        self._model = LGBMClassifier(**self._params)
        self._model.fit(X, y)
        # Map class order to our canonical order
        self._class_order = list(self._model.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (N, 3): columns are [not_churned, vol_churn, invol_churn]."""
        assert self._model is not None, "Call fit() first"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            raw = self._model.predict_proba(X)   # columns follow self._class_order

        # Re-order columns to match our canonical order
        canonical = [c.value for c in _CLASSES]
        idx = [self._class_order.index(c) for c in canonical]
        return raw[:, idx]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "class_order": self._class_order}, path / "model.joblib")

    @classmethod
    def load(cls, path: str | Path) -> LGBMChurnClassifier:
        path = Path(path)
        data = joblib.load(path / "model.joblib")
        obj  = cls.__new__(cls)
        obj._params      = {}
        obj._model       = data["model"]
        obj._class_order = data["class_order"]
        return obj
