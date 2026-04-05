"""
Seed-ensemble wrapper for TwoStageClassifier.

Trains N independent TwoStageClassifier instances with different random seeds,
averages their predict_proba() outputs, then exposes the same calibrate() /
predict_labels() interface so the rest of the pipeline is unchanged.

Averaging before calibration reduces LGBM's sampling variance and typically
lifts Macro F1 by 0.01–0.03 with no additional data or architecture changes.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from churn.classification.twostage import TwoStageClassifier
from churn.domain import ChurnLabel


class EnsembleTwoStageClassifier:
    """
    Trains `len(seeds)` TwoStageClassifiers and averages their probability outputs.

    Implements the same interface as TwoStageClassifier:
      - predict_proba(X) → (N, 3) averaged joint probabilities
      - calibrate(proba_val, y_val) → grid-searches t_churn × t_vol on averaged proba
      - predict_labels(proba) → threshold-adjusted label strings
      - save(path) / load(path) for persistence
    """

    def __init__(
        self,
        seeds: list[int] | None = None,
        n_estimators: int = 1000,
        learning_rate: float = 0.0124,
        num_leaves: int = 129,
        min_child_samples: int = 57,
        subsample: float = 0.703,
        colsample_bytree: float = 0.687,
        early_stopping_rounds: int = 50,
        n_jobs: int = -1,
    ) -> None:
        self._seeds = seeds or [42, 123, 7]
        _shared = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            early_stopping_rounds=early_stopping_rounds,
            n_jobs=n_jobs,
        )
        self._members: list[TwoStageClassifier] = [
            TwoStageClassifier(random_state=seed, **_shared)
            for seed in self._seeds
        ]
        self._t_churn: float = 0.5
        self._t_vol:   float = 0.5

    # ------------------------------------------------------------------
    # ChurnClassifier protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> EnsembleTwoStageClassifier:
        for i, member in enumerate(self._members):
            print(f"  [Ensemble] Training member {i+1}/{len(self._members)} "
                  f"(seed={self._seeds[i]})...")
            member.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average predict_proba across all members → (N, 3)."""
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            probas = np.stack([m.predict_proba(X) for m in self._members], axis=0)
        return probas.mean(axis=0)

    # ------------------------------------------------------------------
    # Threshold calibration (mirrors TwoStageClassifier.calibrate)
    # ------------------------------------------------------------------

    def calibrate(self, proba_val: np.ndarray, y_val: np.ndarray) -> EnsembleTwoStageClassifier:
        """Grid-search t_churn × t_vol to maximise Weighted F1 on averaged val probabilities."""
        t_churn_grid = np.arange(0.20, 0.75, 0.025)
        t_vol_grid   = np.arange(0.30, 0.71, 0.025)

        best_f1 = -1.0
        best_tc = self._t_churn
        best_tv = self._t_vol

        p_churned   = proba_val[:, 1] + proba_val[:, 2]
        p_vol_ratio = proba_val[:, 1] / (p_churned + 1e-9)

        for tc in t_churn_grid:
            is_churned = p_churned >= tc
            for tv in t_vol_grid:
                preds = np.where(
                    ~is_churned,
                    ChurnLabel.NOT_CHURNED.value,
                    np.where(
                        p_vol_ratio >= tv,
                        ChurnLabel.VOL_CHURN.value,
                        ChurnLabel.INVOL_CHURN.value,
                    ),
                )
                f1 = f1_score(y_val, preds, average="weighted", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_tc = tc
                    best_tv = tv

        self._t_churn = float(best_tc)
        self._t_vol   = float(best_tv)
        print(
            f"Calibrated thresholds: t_churn={self._t_churn:.3f}  "
            f"t_vol={self._t_vol:.3f}  val Weighted F1={best_f1:.4f}"
        )
        return self

    def predict_labels(self, proba: np.ndarray) -> np.ndarray:
        """Apply calibrated thresholds to a (N, 3) probability array."""
        p_churned   = proba[:, 1] + proba[:, 2]
        p_vol_ratio = proba[:, 1] / (p_churned + 1e-9)
        return np.where(
            p_churned < self._t_churn,
            ChurnLabel.NOT_CHURNED.value,
            np.where(
                p_vol_ratio >= self._t_vol,
                ChurnLabel.VOL_CHURN.value,
                ChurnLabel.INVOL_CHURN.value,
            ),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "members":  self._members,
                "seeds":    self._seeds,
                "t_churn":  self._t_churn,
                "t_vol":    self._t_vol,
            },
            path / "model.joblib",
        )

    @classmethod
    def load(cls, path: str | Path) -> EnsembleTwoStageClassifier:
        path = Path(path)
        data = joblib.load(path / "model.joblib")
        obj = cls.__new__(cls)
        obj._members  = data["members"]
        obj._seeds    = data["seeds"]
        obj._t_churn  = data.get("t_churn", 0.5)
        obj._t_vol    = data.get("t_vol",   0.5)
        return obj
