"""Unit tests for LGBMChurnClassifier."""
from __future__ import annotations

import numpy as np
import pytest

from churn.classification.lgbm import LGBMChurnClassifier
from churn.domain import ChurnLabel


def _make_toy_data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 3 classes: equal split
    X = rng.standard_normal((n, 10)).astype(np.float32)
    # Add class-specific signal so the model can learn something
    X[:n//3, 0] += 3.0          # not_churned
    X[n//3:2*n//3, 1] += 3.0   # vol_churn
    X[2*n//3:, 2] += 3.0       # invol_churn

    y = np.array(
        ["not_churned"] * (n // 3)
        + ["vol_churn"] * (n // 3)
        + ["invol_churn"] * (n - 2 * (n // 3))
    )
    return X, y


class TestLGBMChurnClassifier:

    def test_predict_proba_shape(self):
        X, y = _make_toy_data()
        clf = LGBMChurnClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X[:5])
        assert proba.shape == (5, 3)

    def test_predict_proba_sums_to_one(self):
        X, y = _make_toy_data()
        clf = LGBMChurnClassifier(n_estimators=10)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_column_order_is_canonical(self):
        """
        LGBM internally sorts classes alphabetically: invol_churn, not_churned, vol_churn.
        predict_proba must reorder to our canonical: not_churned, vol_churn, invol_churn.

        We verify by training on data where one class dominates and checking that the
        dominant class gets high probability in the correct column position.
        """
        rng = np.random.default_rng(42)
        n = 300
        # Strong invol_churn signal on feature 0
        X = rng.standard_normal((n, 5)).astype(np.float32)
        X[:n//3,   0] -= 5.0   # not_churned: feature 0 very negative
        X[n//3:2*n//3, 0] += 0.0  # vol_churn: neutral
        X[2*n//3:, 0] += 5.0   # invol_churn: feature 0 very positive

        y = np.array(
            ["not_churned"] * (n // 3)
            + ["vol_churn"] * (n // 3)
            + ["invol_churn"] * (n - 2 * (n // 3))
        )
        clf = LGBMChurnClassifier(n_estimators=50)
        clf.fit(X, y)

        # A sample with high feature 0 should have high invol_churn probability
        x_invol = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        proba_invol = clf.predict_proba(x_invol)[0]
        # Column 2 = invol_churn in canonical order
        assert proba_invol[2] > proba_invol[0], (
            f"Expected invol_churn (col 2) > not_churned (col 0), got {proba_invol}"
        )
        assert proba_invol[2] > proba_invol[1], (
            f"Expected invol_churn (col 2) > vol_churn (col 1), got {proba_invol}"
        )

        # A sample with very negative feature 0 should have high not_churned probability
        x_not = np.array([[-5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        proba_not = clf.predict_proba(x_not)[0]
        # Column 0 = not_churned
        assert proba_not[0] > proba_not[1]
        assert proba_not[0] > proba_not[2]

    def test_save_load_roundtrip(self, tmp_path):
        X, y = _make_toy_data()
        clf = LGBMChurnClassifier(n_estimators=10)
        clf.fit(X, y)
        original_proba = clf.predict_proba(X[:10])

        clf.save(tmp_path / "lgbm_test")
        loaded = LGBMChurnClassifier.load(tmp_path / "lgbm_test")
        loaded_proba = loaded.predict_proba(X[:10])

        np.testing.assert_allclose(original_proba, loaded_proba, atol=1e-5)

    def test_fit_returns_self(self):
        X, y = _make_toy_data(n=60)
        clf = LGBMChurnClassifier(n_estimators=5)
        result = clf.fit(X, y)
        assert result is clf

    def test_not_fitted_raises(self):
        clf = LGBMChurnClassifier()
        X = np.zeros((3, 5), dtype=np.float32)
        with pytest.raises(AssertionError):
            clf.predict_proba(X)
