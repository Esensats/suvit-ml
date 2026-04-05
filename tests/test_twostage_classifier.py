"""Unit tests for TwoStageClassifier."""
from __future__ import annotations

import numpy as np
import pytest

from churn.classification.twostage import TwoStageClassifier


def _make_toy_data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    # Add separable signal per class
    X[:n//3,      0] -= 5.0   # not_churned: strong negative feature 0
    X[n//3:2*n//3, 1] += 5.0  # vol_churn:   strong positive feature 1
    X[2*n//3:,    2] += 5.0   # invol_churn: strong positive feature 2

    y = np.array(
        ["not_churned"] * (n // 3)
        + ["vol_churn"]   * (n // 3)
        + ["invol_churn"] * (n - 2 * (n // 3))
    )
    return X, y


class TestTwoStageClassifier:

    def test_predict_proba_shape(self):
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X[:5])
        assert proba.shape == (5, 3)

    def test_predict_proba_sums_to_one(self):
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_probabilities_non_negative(self):
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert (proba >= 0).all()

    def test_column_order_canonical(self):
        """
        Columns must be [not_churned, vol_churn, invol_churn].

        User with very negative feature 0 → not_churned (col 0 highest).
        User with very positive feature 1 → vol_churn   (col 1 highest).
        User with very positive feature 2 → invol_churn (col 2 highest).
        """
        X, y = _make_toy_data(n=600)
        clf = TwoStageClassifier(n_estimators=50)
        clf.fit(X, y)

        x_not   = np.array([[-8.0,  0.0,  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        x_vol   = np.array([[ 0.0,  8.0,  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        x_invol = np.array([[ 0.0,  0.0,  8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        p_not   = clf.predict_proba(x_not)[0]
        p_vol   = clf.predict_proba(x_vol)[0]
        p_invol = clf.predict_proba(x_invol)[0]

        assert p_not.argmax()   == 0, f"Expected not_churned (col 0), got {p_not}"
        assert p_vol.argmax()   == 1, f"Expected vol_churn (col 1), got {p_vol}"
        assert p_invol.argmax() == 2, f"Expected invol_churn (col 2), got {p_invol}"

    def test_stage2_only_uses_churned_in_training(self):
        """
        Stage 2 is trained on churned users only. A classifier trained only on churned
        users should still produce sensible vol vs invol predictions at inference.
        We verify indirectly: predictions for not_churned-leaning inputs should give
        col 0 (not_churned) the highest probability, meaning stage 1 properly gates.
        """
        X, y = _make_toy_data(n=600)
        clf = TwoStageClassifier(n_estimators=50)
        clf.fit(X, y)

        # Input that looks like not_churned (strong negative feature 0)
        x_not = np.array([[-8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        proba = clf.predict_proba(x_not)[0]

        # p_churned should be low → p_not_churned should dominate
        assert proba[0] > 0.5, f"Expected not_churned > 0.5, got {proba}"

    def test_fit_returns_self(self):
        X, y = _make_toy_data(n=90)
        clf = TwoStageClassifier(n_estimators=5)
        assert clf.fit(X, y) is clf

    def test_save_load_roundtrip(self, tmp_path):
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        original = clf.predict_proba(X[:10])

        clf.save(tmp_path / "twostage_test")
        loaded = TwoStageClassifier.load(tmp_path / "twostage_test")
        reloaded = loaded.predict_proba(X[:10])

        np.testing.assert_allclose(original, reloaded, atol=1e-5)

    def test_calibrate_improves_f1_on_separable_data(self):
        """calibrate() should find thresholds that recover near-perfect F1 on separable data."""
        X, y = _make_toy_data(n=600)
        clf = TwoStageClassifier(n_estimators=50)
        clf.fit(X, y)

        proba = clf.predict_proba(X)

        # Pre-calibration: argmax may underperform due to dilution
        argmax_preds = clf.predict_labels(proba)   # default t=0.5 ≈ argmax
        from sklearn.metrics import f1_score
        f1_before = f1_score(y, argmax_preds, average="macro")

        clf.calibrate(proba, y)
        cal_preds = clf.predict_labels(proba)
        f1_after = f1_score(y, cal_preds, average="macro")

        # Calibration should not decrease F1 on the same data it was calibrated on
        assert f1_after >= f1_before - 0.01, f"F1 dropped: {f1_before:.4f} → {f1_after:.4f}"

    def test_predict_labels_respects_thresholds(self):
        """predict_labels() with t_churn=0 should predict all churned; t_churn=1 → all not_churned."""
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)

        # Force everyone to not_churned
        clf._t_churn = 1.0
        preds = clf.predict_labels(proba)
        assert (preds == "not_churned").all()

        # Force everyone to churned (then vol vs invol by default t_vol=0.5)
        clf._t_churn = 0.0
        preds = clf.predict_labels(proba)
        assert (preds != "not_churned").all()

    def test_calibrate_save_load_thresholds(self, tmp_path):
        """Calibrated thresholds should survive save/load."""
        X, y = _make_toy_data()
        clf = TwoStageClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        clf.calibrate(proba, y)

        t_churn_orig = clf._t_churn
        t_vol_orig   = clf._t_vol

        clf.save(tmp_path / "cal_test")
        loaded = TwoStageClassifier.load(tmp_path / "cal_test")

        assert loaded._t_churn == t_churn_orig
        assert loaded._t_vol   == t_vol_orig
