"""Unit tests for EnsembleTwoStageClassifier."""
from __future__ import annotations

import numpy as np
import pytest

from churn.classification.ensemble import EnsembleTwoStageClassifier


def _make_toy_data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    X[:n//3,       0] -= 5.0
    X[n//3:2*n//3, 1] += 5.0
    X[2*n//3:,     2] += 5.0
    y = np.array(
        ["not_churned"] * (n // 3)
        + ["vol_churn"]   * (n // 3)
        + ["invol_churn"] * (n - 2 * (n // 3))
    )
    return X, y


class TestEnsembleTwoStageClassifier:

    def test_predict_proba_shape(self):
        X, y = _make_toy_data()
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X[:5])
        assert proba.shape == (5, 3)

    def test_predict_proba_sums_to_one(self):
        X, y = _make_toy_data()
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_predict_proba_between_zero_and_one(self):
        X, y = _make_toy_data()
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_averaging_differs_from_single_member(self):
        """Ensemble average should not exactly match any single member."""
        X, y = _make_toy_data(n=300)
        clf = EnsembleTwoStageClassifier(seeds=[42, 123], n_estimators=20)
        clf.fit(X, y)
        ensemble_proba = clf.predict_proba(X[:20])
        member_proba   = clf._members[0].predict_proba(X[:20])
        assert not np.allclose(ensemble_proba, member_proba, atol=1e-4), \
            "Ensemble should differ from single member (different seeds)"

    def test_calibrate_and_predict_labels(self):
        X, y = _make_toy_data(n=600)
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=30)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        clf.calibrate(proba, y)
        labels = clf.predict_labels(proba)
        assert labels.shape == (len(y),)
        assert set(labels).issubset({"not_churned", "vol_churn", "invol_churn"})

    def test_save_load_roundtrip(self, tmp_path):
        X, y = _make_toy_data()
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=10)
        clf.fit(X, y)
        original = clf.predict_proba(X[:10])

        clf.save(tmp_path / "ensemble_test")
        loaded = EnsembleTwoStageClassifier.load(tmp_path / "ensemble_test")
        reloaded = loaded.predict_proba(X[:10])

        np.testing.assert_allclose(original, reloaded, atol=1e-5)

    def test_save_load_preserves_thresholds(self, tmp_path):
        X, y = _make_toy_data()
        clf = EnsembleTwoStageClassifier(seeds=[0, 1], n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        clf.calibrate(proba, y)

        clf.save(tmp_path / "cal_ensemble")
        loaded = EnsembleTwoStageClassifier.load(tmp_path / "cal_ensemble")

        assert loaded._t_churn == clf._t_churn
        assert loaded._t_vol   == clf._t_vol

    def test_fit_returns_self(self):
        X, y = _make_toy_data(n=90)
        clf = EnsembleTwoStageClassifier(seeds=[0], n_estimators=5)
        assert clf.fit(X, y) is clf
