"""
Static (non-temporal) feature extractor.

Covers: subscription plan, country, quiz/onboarding answers, purchase aggregates,
static payment-method signals, failure timing, subscription age, and activity flags.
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

    # Verbose → canonical form mapping.
    # The quiz UI changed over time: older cohorts got title-case verbose labels,
    # newer cohorts get kebab-case abbreviated labels for the same concepts.
    # Normalising before label encoding prevents the encoder from treating them
    # as distinct categories and breaks the OOT distribution shift.
    _QUIZ_NORMALISE: dict[str, dict[str, str]] = {
        "frustration": {
            "High cost of top models": "high-cost",
            "Inconsistent results":    "inconsistent",
            "Limited generations":     "limited",
            "Hard to prompt":          "hard-prompt",
            "AI is confusing to me":   "confusing",
            "Other":                   "other",
        },
        "first_feature": {
            "Video Generations":           "video-creation",
            "Video Generation":            "video-creation",
            "Image Generation":            "image-creation",
            "Lipsync & Talking Avatars":   "talking-avatars",
            "Upscale":                     "upscale",
            "Viral Social Media Content":  "viral-effects",
            "Image Editing & Inpaint":     "edit-image",
        },
    }

    def __init__(self) -> None:
        self._country_freq: dict[str, float] = {}
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._sub_min_date: pd.Timestamp | None = None
        self._sub_max_days: int = 10_000  # clip upper bound; set during fit

    # ------------------------------------------------------------------
    # FeatureExtractor protocol
    # ------------------------------------------------------------------

    def _normalise_quiz(self, quiz: pd.DataFrame) -> pd.DataFrame:
        """Apply canonical-form normalisation to quiz categoricals in-place."""
        quiz = quiz.copy()
        for col, mapping in self._QUIZ_NORMALISE.items():
            if col in quiz.columns:
                quiz[col] = quiz[col].replace(mapping)
        return quiz

    def fit(self, data: RawData, labels: pd.Series | None = None) -> StaticFeatureExtractor:
        props = data["properties"]
        quiz  = self._normalise_quiz(data["quiz"])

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

        # Subscription age anchor — earliest/latest subscriber in training set
        if "subscription_start_date" in props.columns:
            dates = pd.to_datetime(props["subscription_start_date"], utc=True, errors="coerce")
            self._sub_min_date = dates.min()
            self._sub_max_days = int(
                (dates.max() - self._sub_min_date).days
            )

        return self

    def transform(self, data: RawData) -> pd.DataFrame:
        users  = data["users"][["user_id"]].copy()
        props  = data["properties"]
        quiz   = self._normalise_quiz(data["quiz"])
        purch  = data["purchases"]
        txat   = data["transactions"]
        gen    = data.get("generations", pd.DataFrame())

        feat = users.copy()
        feat = feat.merge(self._properties_features(props), on="user_id", how="left")
        feat = feat.merge(self._quiz_features(quiz),        on="user_id", how="left")
        feat = feat.merge(self._purchase_features(purch),   on="user_id", how="left")
        feat = feat.merge(self._payment_features(txat),     on="user_id", how="left")
        feat = feat.merge(self._engagement_at_failure(txat, gen), on="user_id", how="left")

        # Zero-generation-activity flag: users never seen in the generations table
        gen_uids = set(gen["user_id"].unique()) if not gen.empty else set()
        feat["has_zero_gen_activity"] = (~feat["user_id"].isin(gen_uids)).astype(int)

        feat = feat.fillna(0)

        # Interaction features (computed after fillna so all values are numeric)
        # High-plan user + payment failure → strong invol_churn signal
        # High-plan user + active at failure → "wanted to stay but couldn't pay"
        feat["plan_x_failure_rate"]      = feat["subscription_plan_ord"] * feat["failure_rate"]
        feat["plan_x_active_at_failure"] = feat["subscription_plan_ord"] * feat["active_at_failure"]

        return feat

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _properties_features(self, props: pd.DataFrame) -> pd.DataFrame:
        df = props[["user_id"]].copy()

        # Subscription plan — ordinal encoding (Basic=0 … Ultimate=3)
        if "subscription_plan" in props.columns:
            df["subscription_plan_ord"] = (
                props["subscription_plan"].map(self._PLAN_ORDER).fillna(-1).astype(int)
            )
        else:
            df["subscription_plan_ord"] = -1

        # Country — frequency encoding (log-smoothed; unseen countries → 0)
        if "country_code" in props.columns:
            df["country_freq"] = props["country_code"].map(self._country_freq).fillna(0.0)
        else:
            df["country_freq"] = 0.0

        # sub_age_days omitted: it's anchored to training-period start and is
        # constant for all test users (all clip to training max), making it
        # an OOT artifact that biases the classifier toward vol_churn.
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

        # Country mismatch rate
        mismatch = (
            txat.assign(
                mismatch=(txat["billing_address_country"] != txat["card_country"]).astype(int)
            )
            .groupby("user_id")["mismatch"].mean()
            .rename("billing_card_mismatch_rate")
            .reset_index()
        )
        agg = agg.merge(mismatch, on="user_id", how="left")

        # ------------------------------------------------------------------
        # Failure timing: when in the 0-13 day window did failures cluster?
        # ------------------------------------------------------------------
        t_all = txat.copy()
        t_all["_time"] = pd.to_datetime(t_all["transaction_time"], utc=True, errors="coerce")
        user_first = t_all.groupby("user_id")["_time"].min().rename("_first")
        t_all = t_all.merge(user_first, on="user_id")
        t_all["fail_day"] = (
            (t_all["_time"] - t_all["_first"]).dt.days.clip(0, 13).fillna(0).astype(int)
        )

        t_fail = t_all[t_all["failure_code"].notna()]

        _TIMING_COLS = [
            "first_failure_day", "last_failure_day", "failure_recency",
            "failure_day_std", "final_3days_failures",
        ]

        if not t_fail.empty:
            timing = t_fail.groupby("user_id").agg(
                first_failure_day=("fail_day", "min"),
                last_failure_day=("fail_day", "max"),
                failure_day_std=("fail_day", "std"),
            ).reset_index()
            timing["failure_recency"] = timing["last_failure_day"] / 13.0
            timing["failure_day_std"] = timing["failure_day_std"].fillna(0.0)

            # Failures concentrated in the final 3 days of the window → renewal boundary
            final3 = (
                t_fail[t_fail["fail_day"] >= 11]
                .groupby("user_id").size()
                .rename("final_3days_failures")
                .reset_index()
            )
            timing = timing.merge(final3, on="user_id", how="left")
            timing["final_3days_failures"] = timing["final_3days_failures"].fillna(0)

            agg = agg.merge(timing, on="user_id", how="left")
        else:
            for col in _TIMING_COLS:
                agg[col] = 0

        # Ensure columns always present (users with no failures get NaN→0 via transform fillna)
        for col in _TIMING_COLS:
            if col not in agg.columns:
                agg[col] = 0

        return agg

    def _engagement_at_failure(
        self, txat: pd.DataFrame, gen: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Was the user actively generating content around their most recent payment failure?

        Invol-churners typically had normal/high activity when the payment failed —
        they wanted to stay but couldn't pay.  Vol-churners were already disengaged
        before any payment event.

        Features:
          gens_on_last_fail_day     — generations on the exact calendar day of last failure
          gens_3d_around_last_fail  — generations within ±1 day of last failure
          active_at_failure         — binary flag (gens_3d > 0)
        """
        _COLS = ["user_id", "gens_on_last_fail_day", "gens_3d_around_last_fail", "active_at_failure"]

        if txat.empty:
            return pd.DataFrame(columns=_COLS)

        t = txat.copy()
        t["_time"] = pd.to_datetime(t["transaction_time"], utc=True, errors="coerce")
        failures = t[t["failure_code"].notna()].copy()

        if failures.empty:
            return pd.DataFrame(columns=_COLS)

        # Most recent failure date (normalised to calendar day) per user
        last_fail = (
            failures.groupby("user_id")["_time"]
            .max()
            .dt.normalize()
            .rename("_last_fail_date")
            .reset_index()
        )

        if gen.empty:
            last_fail["gens_on_last_fail_day"]    = 0
            last_fail["gens_3d_around_last_fail"] = 0
            last_fail["active_at_failure"]        = 0
            return last_fail[_COLS]

        # Daily generation counts per user (calendar day)
        g = gen.copy()
        g["_gdate"] = pd.to_datetime(g["created_at"], utc=True, errors="coerce").dt.normalize()
        daily_gens = (
            g.groupby(["user_id", "_gdate"])
            .size()
            .reset_index(name="n_gens")
        )

        # Join failure dates with daily gen counts; compute day delta
        merged = last_fail.merge(daily_gens, on="user_id", how="left")
        merged["_delta"] = (
            (merged["_gdate"] - merged["_last_fail_date"])
            .dt.days.abs()
            .fillna(999)
        )

        on_day = (
            merged[merged["_delta"] == 0]
            .groupby("user_id")["n_gens"].sum()
            .rename("gens_on_last_fail_day")
            .reset_index()
        )
        within_1day = (
            merged[merged["_delta"] <= 1]
            .groupby("user_id")["n_gens"].sum()
            .rename("gens_3d_around_last_fail")
            .reset_index()
        )

        result = last_fail[["user_id"]].merge(on_day,     on="user_id", how="left")
        result = result.merge(within_1day, on="user_id", how="left")
        result["gens_on_last_fail_day"]    = result["gens_on_last_fail_day"].fillna(0)
        result["gens_3d_around_last_fail"] = result["gens_3d_around_last_fail"].fillna(0)
        result["active_at_failure"]        = (result["gens_3d_around_last_fail"] > 0).astype(int)
        return result[_COLS]

    def save(self, path: str | Path) -> None:
        joblib.dump(
            {
                "country_freq":   self._country_freq,
                "label_encoders": self._label_encoders,
                "sub_min_date":   self._sub_min_date,
                "sub_max_days":   self._sub_max_days,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> StaticFeatureExtractor:
        obj  = cls.__new__(cls)
        data = joblib.load(path)
        obj._country_freq    = data["country_freq"]
        obj._label_encoders  = data["label_encoders"]
        obj._sub_min_date    = data.get("sub_min_date")
        obj._sub_max_days    = data.get("sub_max_days", 10_000)
        return obj
