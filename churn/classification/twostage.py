"""
Two-stage churn classifier.

Stage 1: binary  — not_churned vs churned
Stage 2: binary  — vol_churn vs invol_churn  (trained on churned users only)

Joint probability decomposition:
    P(vol_churn)   = P(churned) × P(vol  | churned)
    P(invol_churn) = P(churned) × P(invol | churned)
    P(not_churned) = 1 - P(churned)

The probabilistic chaining dilutes churned classes at the argmax boundary:
p_not wins whenever p_churned < ~0.67 (for equal vol/invol split), vs.
the intuitive 0.50 threshold.  calibrate() finds the optimal decision
thresholds on a held-out validation set to recover Macro F1.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping as lgbm_early_stopping, log_evaluation
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from churn.domain import ChurnLabel


class TwoStageClassifier:
    """
    sklearn-style wrapper implementing the ChurnClassifier protocol.

    Stage 1 separates not_churned from {vol_churn, invol_churn}.
    Stage 2 separates vol_churn from invol_churn within the churned population.

    After calling calibrate(), predict_labels() uses optimised decision
    thresholds rather than argmax, which substantially improves Macro F1.
    predict_proba() always returns the raw joint probabilities (unaffected
    by calibration) so PR-AUC is computed on the true probability scores.
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.0124,   # Optuna best
        num_leaves: int = 129,           # Optuna best
        min_child_samples: int = 57,     # Optuna best
        subsample: float = 0.703,        # Optuna best
        colsample_bytree: float = 0.687, # Optuna best
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
        early_stopping_rounds: int = 50,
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
        self._early_stopping_rounds = early_stopping_rounds
        # Decision thresholds; defaults replicate argmax on raw proba
        self._t_churn: float = 0.5
        self._t_vol:   float = 0.5

    # ------------------------------------------------------------------
    # ChurnClassifier protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> TwoStageClassifier:
        """y: array of ChurnLabel string values."""
        _callbacks = [
            lgbm_early_stopping(self._early_stopping_rounds, verbose=False),
            log_evaluation(0),
        ]

        # Stage 1: not_churned vs churned
        y_s1 = (y != ChurnLabel.NOT_CHURNED.value).astype(int)
        X_tr1, X_ev1, y_tr1, y_ev1 = train_test_split(
            X, y_s1, test_size=0.1, random_state=42, stratify=y_s1
        )
        self._stage1.fit(X_tr1, y_tr1, eval_set=[(X_ev1, y_ev1)], callbacks=_callbacks)
        print(f"  Stage-1 best iteration: {self._stage1.best_iteration_}")

        # Stage 2: vol_churn vs invol_churn (churned users only)
        churned = y != ChurnLabel.NOT_CHURNED.value
        y_s2    = (y[churned] == ChurnLabel.VOL_CHURN.value).astype(int)
        X_ch    = X[churned]
        X_tr2, X_ev2, y_tr2, y_ev2 = train_test_split(
            X_ch, y_s2, test_size=0.1, random_state=42, stratify=y_s2
        )
        self._stage2.fit(X_tr2, y_tr2, eval_set=[(X_ev2, y_ev2)], callbacks=_callbacks)
        print(f"  Stage-2 best iteration: {self._stage2.best_iteration_}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns (N, 3) raw joint probabilities: [not_churned, vol_churn, invol_churn].
        These are NOT threshold-adjusted — use predict_labels() for classification.
        """
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            s1 = self._stage1.predict_proba(X)
            s2 = self._stage2.predict_proba(X)

        p_churned = s1[:, 1]
        p_vol_given_churned = s2[:, 1]

        return np.column_stack([
            1.0 - p_churned,
            p_churned * p_vol_given_churned,
            p_churned * (1.0 - p_vol_given_churned),
        ])

    # ------------------------------------------------------------------
    # Threshold calibration
    # ------------------------------------------------------------------

    def calibrate(self, proba_val: np.ndarray, y_val: np.ndarray) -> TwoStageClassifier:
        """
        Grid-search t_churn × t_vol to maximise Weighted F1 on a held-out set.

        proba_val : (N, 3) output of predict_proba() on the validation set
        y_val     : (N,) array of true ChurnLabel string values

        Sets self._t_churn and self._t_vol; returns self for chaining.
        """
        t_churn_grid = np.arange(0.20, 0.75, 0.025)
        t_vol_grid   = np.arange(0.30, 0.71, 0.025)

        best_f1  = -1.0
        best_tc  = self._t_churn
        best_tv  = self._t_vol

        p_churned = proba_val[:, 1] + proba_val[:, 2]   # precompute once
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
        """
        Apply calibrated thresholds to a (N, 3) probability array.
        Returns (N,) array of ChurnLabel value strings.
        """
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
                "stage1":   self._stage1,
                "stage2":   self._stage2,
                "t_churn":  self._t_churn,
                "t_vol":    self._t_vol,
            },
            path / "model.joblib",
        )

    @classmethod
    def load(cls, path: str | Path) -> TwoStageClassifier:
        path = Path(path)
        data = joblib.load(path / "model.joblib")
        obj  = cls.__new__(cls)
        obj._stage1   = data["stage1"]
        obj._stage2   = data["stage2"]
        obj._t_churn  = data.get("t_churn", 0.5)
        obj._t_vol    = data.get("t_vol",   0.5)
        return obj
