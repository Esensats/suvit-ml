"""
Integration tests for InferencePipeline.

These tests verify that predict() and predict_batch() produce consistent
results, and that the StandardScaler is applied in both paths.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler

from churn.classification.lgbm import LGBMChurnClassifier
from churn.config import VAEConfig, UMAPConfig, HDBSCANConfig, PipelineConfig
from churn.pipeline.inference import InferencePipeline
from tests.conftest import make_raw_data


# ---------------------------------------------------------------------------
# Minimal stub implementations of the protocol components
# ---------------------------------------------------------------------------

class _IdentityEncoder:
    """Trivial encoder: mu=input[:, :16], sigma=ones."""
    def fit(self, X): return self
    def encode(self, X):
        d = min(16, X.shape[1])
        mu    = X[:, :d].astype(np.float32)
        sigma = np.ones((X.shape[0], d), dtype=np.float32)
        return mu, sigma
    def save(self, path): pass
    def decode(self, z): return z


class _IdentityReducer:
    """Passes first 2 features as 'reduced' coords."""
    def fit(self, X): return self
    def transform(self, X): return X[:, :2].astype(np.float32)
    def save(self, path): pass


class _SingleCluster:
    """Assigns every point to cluster 0."""
    def fit(self, X, feature_df=None): return self
    def predict(self, X): return np.zeros(len(X), dtype=int)
    def profiles(self):
        from churn.domain import ClusterProfile, ChurnLabel
        return {0: ClusterProfile(
            cluster_id=0, name="TestCluster", size=100, churn_rate=0.3,
            dominant_churn_type=ChurnLabel.VOL_CHURN, top_features={},
            description="test", recommended_action="do nothing",
        )}
    def save(self, path): pass


class _IdentityBuilder:
    """Builds a (N, 14, 12) all-zeros temporal matrix."""
    def fit(self, data): return self
    def transform(self, data):
        uids = data["users"]["user_id"].tolist()
        mat = np.zeros((len(uids), 14, 12), dtype=np.float32)
        return mat, uids


class _IdentityFeatureExtractor:
    """Returns user_id + 5 constant features."""
    def fit(self, data, labels=None): return self
    def transform(self, data):
        users = data["users"][["user_id"]].copy()
        for i in range(5):
            users[f"feat_{i}"] = float(i)
        return users
    def fit_transform(self, data, labels=None):
        return self.fit(data, labels).transform(data)
    def save(self, path): pass


def _build_inference_pipeline(n_features: int = 37) -> InferencePipeline:
    """Build a minimal InferencePipeline with stub components and a real StandardScaler."""
    # Simulate fitted state
    flat_dim = 14 * 12
    flat_mean = np.zeros((1, flat_dim), dtype=np.float32)
    flat_std  = np.ones((1, flat_dim), dtype=np.float32)

    # Scaler fitted on 5 static + 16 mu + 16 sigma = 37 features
    scaler = StandardScaler()
    scaler.fit(np.random.randn(100, n_features))

    # Feature columns: 5 static + 16 vae_mu + 16 vae_sigma
    feature_cols = [f"feat_{i}" for i in range(5)] + \
                   [f"vae_mu_{i}" for i in range(16)] + \
                   [f"vae_sigma_{i}" for i in range(16)]

    clf = LGBMChurnClassifier(n_estimators=10)
    X_train = np.random.randn(90, n_features).astype(np.float32)
    y_train = np.array(["not_churned"] * 30 + ["vol_churn"] * 30 + ["invol_churn"] * 30)
    clf.fit(X_train, y_train)

    return InferencePipeline(
        feature_extractor=_IdentityFeatureExtractor(),
        matrix_builder=_IdentityBuilder(),
        encoder=_IdentityEncoder(),
        reducer=_IdentityReducer(),
        clusterer=_SingleCluster(),
        classifier=clf,
        flat_mean=flat_mean,
        flat_std=flat_std,
        feature_cols=feature_cols,
        scaler=scaler,
    )


class TestPredictBatchScalerConsistency:

    def test_predict_batch_applies_scaler(self):
        """
        predict() and predict_batch() must produce the same probabilities.

        If predict_batch() omits the scaler, the classifier receives unscaled
        features and will output different probabilities than predict().
        """
        pipeline = _build_inference_pipeline()
        user_ids = ["u1", "u2", "u3"]
        data = make_raw_data(user_ids)

        # Batch predictions
        batch_df = pipeline.predict_batch(data)
        batch_df = batch_df.set_index("user_id")

        # Single-user predictions via the event-driven path
        from churn.domain import UserEvent, UserProperties
        for uid in user_ids:
            event = UserEvent(
                user_id=uid,
                properties=UserProperties(
                    subscription_plan="Higgsfield Pro",
                    country_code="US",
                    subscription_start_date="1067-01-01",
                ),
            )
            single = pipeline.predict(event)

            batch_row = batch_df.loc[uid]
            np.testing.assert_allclose(
                single.label_probabilities[single.predicted_label],
                float(batch_row[f"p_{batch_row['predicted_label']}"]),
                atol=1e-3,
                err_msg=(
                    f"predict() and predict_batch() disagree for user {uid}. "
                    "This likely means predict_batch() is missing the scaler."
                ),
            )

    def test_predict_batch_without_scaler_still_works(self):
        """When scaler=None, predict_batch must not crash."""
        pipeline = _build_inference_pipeline()
        pipeline._scaler = None  # remove scaler

        user_ids = ["u1"]
        data = make_raw_data(user_ids)
        result = pipeline.predict_batch(data)
        assert len(result) == 1
