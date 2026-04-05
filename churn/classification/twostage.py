"""
Two-stage churn classifier.

Stage 1: binary  — not_churned vs churned
Stage 2: binary  — vol_churn vs invol_churn  (trained on churned users only)

Joint probability decomposition:
    P(vol_churn)   = P(churned) × P(vol  | churned)
    P(invol_churn) = P(churned) × P(invol | churned)
    P(not_churned) = 1 - P(churned)

Benefits over a single 3-class head:
- Stage 2 always sees a 50/50 binary problem regardless of global class balance.
- Stage 2 features can specialise on payment vs. behaviour signals.
- Errors in Stage 1 are the only propagation risk; Stage 1 (churned/not) is an
  easier problem than the full 3-way split.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from churn.domain import ChurnLabel


class TwoStageClassifier:
    """
    sklearn-style wrapper implementing the ChurnClassifier protocol.

    Stage 1 separates not_churned from {vol_churn, invol_churn}.
    Stage 2 separates vol_churn from invol_churn within the churned population.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
    ) -> None:
        _shared = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        self._stage1 = LGBMClassifier(**_shared)   # not_churned vs churned
        self._stage2 = LGBMClassifier(**_shared)   # vol_churn vs invol_churn

    # ------------------------------------------------------------------
    # ChurnClassifier protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> TwoStageClassifier:
        """
        y: array of ChurnLabel string values
           ("not_churned", "vol_churn", "invol_churn").
        """
        # Stage 1: 0 = not_churned, 1 = churned
        y_s1 = (y != ChurnLabel.NOT_CHURNED.value).astype(int)
        self._stage1.fit(X, y_s1)

        # Stage 2: 1 = vol_churn, 0 = invol_churn  (churned users only)
        churned = y != ChurnLabel.NOT_CHURNED.value
        X_ch = X[churned]
        y_ch = y[churned]
        y_s2 = (y_ch == ChurnLabel.VOL_CHURN.value).astype(int)
        self._stage2.fit(X_ch, y_s2)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns (N, 3): columns are [not_churned, vol_churn, invol_churn].

        P(churned)     from stage 1.
        P(vol|churned) from stage 2 (applied to ALL rows; stage 1 gates the weight).
        """
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            s1 = self._stage1.predict_proba(X)   # [:, 1] = P(churned)
            s2 = self._stage2.predict_proba(X)   # [:, 1] = P(vol|churned)

        # LGBMClassifier with binary labels sorts classes as [0, 1]
        p_churned           = s1[:, 1]
        p_vol_given_churned = s2[:, 1]

        p_not_churned = 1.0 - p_churned
        p_vol         = p_churned * p_vol_given_churned
        p_invol       = p_churned * (1.0 - p_vol_given_churned)

        return np.column_stack([p_not_churned, p_vol, p_invol])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"stage1": self._stage1, "stage2": self._stage2}, path / "model.joblib")

    @classmethod
    def load(cls, path: str | Path) -> TwoStageClassifier:
        path = Path(path)
        data = joblib.load(path / "model.joblib")
        obj  = cls.__new__(cls)
        obj._stage1 = data["stage1"]
        obj._stage2 = data["stage2"]
        return obj
