"""
Static (non-temporal) feature extractor.

Covers: subscription plan, country, quiz/onboarding answers, purchase aggregates,
and static payment-method signals from transaction attempts.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from churn.protocols import RawData


class StaticFeatureExtractor:
    """Produces one row of numeric/encoded features per user from non-temporal tables."""

    _PLAN_ORDER = {
        "Higgsfield Basic": 0,
        "Higgsfield Creator": 1,
        "Higgsfield Pro": 2,
        "Higgsfield Ultimate": 3,
    }
    _EXPERIENCE_ORDER = {"beginner": 0, "intermediate": 1, "advanced": 2, "expert": 3}
    _CATEGORICAL_QUIZ = ["flow_type", "usage_plan", "frustration", "first_feature"]

    def __init__(self) -> None:
        self._country_freq: dict[str, float] = {}
        self._label_encoders: dict[str, LabelEncoder] = {}

    # ------------------------------------------------------------------
    # FeatureExtractor protocol
    # ------------------------------------------------------------------

    def fit(self, data: RawData, labels: pd.Series | None = None) -> StaticFeatureExtractor:
        props = data["properties"]
        quiz  = data["quiz"]

        # Country frequency encoding — fitted on training distribution
        self._country_freq = (
            props["country_code"].value_counts(normalize=True).to_dict()
        )

        # Label encoding for low-cardinality quiz categoricals
        for col in self._CATEGORICAL_QUIZ:
            if col in quiz.columns:
                le = LabelEncoder()
                le.fit(quiz[col].fillna("unknown"))
                self._label_encoders[col] = le

        return self

    def transform(self, data: RawData) -> pd.DataFrame:
        users  = data["users"][["user_id"]].copy()
        props  = data["properties"]
        quiz   = data["quiz"]
        purch  = data["purchases"]
        txat   = data["transactions"]

        feat = users.copy()
        feat = feat.merge(self._properties_features(props), on="user_id", how="left")
        feat = feat.merge(self._quiz_features(quiz),       on="user_id", how="left")
        feat = feat.merge(self._purchase_features(purch),  on="user_id", how="left")
        feat = feat.merge(self._payment_features(txat),    on="user_id", how="left")

        return feat.fillna(0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _properties_features(self, props: pd.DataFrame) -> pd.DataFrame:
        # plan_level and country_freq are exactly uniform in the training data
        # (every plan/country has 50/25/25 distribution) — they carry zero signal
        # and are dropped to avoid the model fitting noise.
        df = props[["user_id"]].copy()
        return df

    def _quiz_features(self, quiz: pd.DataFrame) -> pd.DataFrame:
        df = quiz.drop_duplicates(subset="user_id", keep="first").copy()
        df["experience_num"] = df["experience"].map(self._EXPERIENCE_ORDER).fillna(-1)

        for col in self._CATEGORICAL_QUIZ:
            if col in df.columns and col in self._label_encoders:
                le = self._label_encoders[col]
                known = set(le.classes_)
                df[f"{col}_enc"] = (
                    df[col].fillna("unknown")
                          .where(df[col].isin(known), other="unknown")
                          .pipe(lambda s: le.transform(s))
                )
            elif col in df.columns:
                df[f"{col}_enc"] = -1

        # Hard signal: usage_plan=team → 100% not_churned in training data
        if "usage_plan" in df.columns:
            df["is_team_plan"] = (df["usage_plan"] == "team").astype(int)

        keep = (["user_id", "experience_num", "is_team_plan"]
                + [f"{c}_enc" for c in self._CATEGORICAL_QUIZ])
        return df[[c for c in keep if c in df.columns]]

    def _purchase_features(self, purch: pd.DataFrame) -> pd.DataFrame:
        agg = purch.groupby("user_id").agg(
            n_purchases=("transaction_id", "count"),
            total_spend=("purchase_amount_dollars", "sum"),
            n_purchase_types=("purchase_type", "nunique"),
            has_credits_purchase=("purchase_type", lambda x: int((x == "Credits package").any())),
            has_upsell=("purchase_type", lambda x: int((x == "Upsell").any())),
        ).reset_index()
        return agg

    def save(self, path: str | Path) -> None:
        joblib.dump({"country_freq": self._country_freq, "label_encoders": self._label_encoders}, path)

    @classmethod
    def load(cls, path: str | Path) -> StaticFeatureExtractor:
        obj  = cls.__new__(cls)
        data = joblib.load(path)
        obj._country_freq   = data["country_freq"]
        obj._label_encoders = data["label_encoders"]
        return obj

    def _payment_features(self, txat: pd.DataFrame) -> pd.DataFrame:
        agg = txat.groupby("user_id").agg(
            n_tx_attempts=("transaction_id", "count"),
            n_tx_failed=("failure_code", lambda x: x.notna().sum()),
            has_card_declined=("failure_code", lambda x: int((x == "card_declined").any())),
            is_prepaid=("is_prepaid", lambda x: int(x.eq(True).any())),
            is_virtual=("is_virtual", lambda x: int(x.eq(True).any())),
            is_business=("is_business", lambda x: int(x.eq(True).any())),
            n_distinct_card_countries=("card_country", "nunique"),
            n_distinct_billing_countries=("billing_address_country", "nunique"),
            card_switched=("card_brand", lambda x: int(x.nunique() > 1)),
        ).reset_index()
        agg["failure_rate"] = (
            agg["n_tx_failed"] / agg["n_tx_attempts"].clip(lower=1)
        )
        # Country mismatch rate: fraction of attempts where billing ≠ card country
        mismatch = (
            txat.assign(
                mismatch=(txat["billing_address_country"] != txat["card_country"]).astype(int)
            )
            .groupby("user_id")["mismatch"].mean()
            .rename("billing_card_mismatch_rate")
            .reset_index()
        )
        return agg.merge(mismatch, on="user_id", how="left")
