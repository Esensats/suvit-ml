"""Unit tests for StaticFeatureExtractor."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.features.static import StaticFeatureExtractor
from tests.conftest import make_raw_data, make_quiz, make_transactions, make_users


class TestQuizFeatures:

    def test_deduplicates_duplicate_user_ids(self):
        """Quiz table may have multiple rows per user — only first should be kept."""
        quiz = pd.DataFrame([
            {"user_id": "u1", "experience": "beginner", "flow_type": "web",
             "usage_plan": "personal", "frustration": "quality", "first_feature": "video"},
            {"user_id": "u1", "experience": "expert",   "flow_type": "api",
             "usage_plan": "team",     "frustration": "speed",   "first_feature": "image"},
        ])
        data = make_raw_data(["u1"])
        data["quiz"] = quiz

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        row = result[result["user_id"] == "u1"].iloc[0]
        # experience_num for "beginner" is 0, for "expert" it's 3
        assert row["experience_num"] == 0, "Should use first occurrence, not last"
        # usage_plan first row is "personal", not "team"
        assert row["is_team_plan"] == 0

    def test_experience_num_mapping(self):
        exp_map = {"beginner": 0, "intermediate": 1, "advanced": 2, "expert": 3}
        for exp_str, expected_num in exp_map.items():
            data = make_raw_data(["u1"])
            data["quiz"].loc[0, "experience"] = exp_str
            ext = StaticFeatureExtractor()
            ext.fit(data)
            result = ext.transform(data)
            assert result["experience_num"].iloc[0] == expected_num

    def test_is_team_plan_flag(self):
        data = make_raw_data(["u1", "u2"])
        data["quiz"].loc[data["quiz"]["user_id"] == "u1", "usage_plan"] = "team"
        data["quiz"].loc[data["quiz"]["user_id"] == "u2", "usage_plan"] = "personal"

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data).set_index("user_id")

        assert result.loc["u1", "is_team_plan"] == 1
        assert result.loc["u2", "is_team_plan"] == 0

    def test_unknown_experience_gets_minus_one(self):
        data = make_raw_data(["u1"])
        data["quiz"].loc[0, "experience"] = "superhuman"  # not in map
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["experience_num"].iloc[0] == -1


class TestPaymentFeatures:

    def test_failure_rate_calculation(self):
        """2 failed out of 4 attempts → failure_rate = 0.5."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None,            "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa",  "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-02",
             "failure_code": None,            "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa",  "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t3", "transaction_time": "1067-01-03",
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa",  "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
            {"user_id": "u1", "transaction_id": "t4", "transaction_time": "1067-01-04",
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa",  "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        assert result["n_tx_attempts"].iloc[0] == 4
        assert result["n_tx_failed"].iloc[0] == 2
        assert abs(result["failure_rate"].iloc[0] - 0.5) < 1e-6

    def test_is_prepaid_detected(self):
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None, "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": True, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        assert result["is_prepaid"].iloc[0] == 1

    def test_multi_country_flag(self):
        """User with card attempts from 2 different countries should have n_distinct_card_countries=2."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None, "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-02",
             "failure_code": None, "card_country": "GB", "billing_address_country": "GB",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        assert result["n_distinct_card_countries"].iloc[0] == 2

    def test_billing_mismatch_rate(self):
        """1 mismatch out of 2 attempts → billing_card_mismatch_rate = 0.5."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None, "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-02",
             "failure_code": None, "card_country": "DE", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        assert abs(result["billing_card_mismatch_rate"].iloc[0] - 0.5) < 1e-6

    def test_no_transactions_zero_filled(self):
        data = make_raw_data(["u1"])
        data["transactions"] = pd.DataFrame(columns=data["transactions"].columns)

        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)

        assert result["n_tx_attempts"].iloc[0] == 0
        assert result["failure_rate"].iloc[0] == 0

    def test_output_has_no_nulls(self):
        data = make_raw_data(["u1", "u2", "u3"])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert not result.isnull().any().any(), "transform() should fillna(0) everything"


class TestSubscriptionAge:

    def test_earliest_subscriber_has_zero_age(self):
        data = make_raw_data(["u1", "u2"])
        # u1 subscribed on day 1, u2 on day 31 — u1 should get sub_age_days=0
        data["properties"] = pd.DataFrame([
            {"user_id": "u1", "subscription_plan": "Higgsfield Pro", "country_code": "US",
             "subscription_start_date": "1067-01-01"},
            {"user_id": "u2", "subscription_plan": "Higgsfield Pro", "country_code": "US",
             "subscription_start_date": "1067-01-31"},
        ])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data).set_index("user_id")
        assert result.loc["u1", "sub_age_days"] == 0
        assert result.loc["u2", "sub_age_days"] == 30

    def test_sub_age_days_is_non_negative(self):
        data = make_raw_data(["u1"])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert (result["sub_age_days"] >= 0).all()

    def test_no_subscription_date_gives_zero(self):
        """When subscription_start_date column is absent, sub_age_days defaults to 0."""
        data = make_raw_data(["u1"])
        data["properties"] = data["properties"].drop(columns=["subscription_start_date"])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["sub_age_days"].iloc[0] == 0


class TestFailureTimingFeatures:

    def test_first_last_failure_day(self):
        """Failures on days 2 and 10 → first=2, last=10."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t0", "transaction_time": "1067-01-01",
             "failure_code": None,            "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-03",  # day 2
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-11",  # day 10
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["first_failure_day"].iloc[0] == 2
        assert result["last_failure_day"].iloc[0] == 10

    def test_final_3days_failures_count(self):
        """2 failures on days 12 and 13 → final_3days_failures=2."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None,            "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-13",  # day 12
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
            {"user_id": "u1", "transaction_id": "t3", "transaction_time": "1067-01-14",  # day 13
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["final_3days_failures"].iloc[0] == 2

    def test_no_failures_timing_zero_filled(self):
        """User with no failures → all timing features should be 0."""
        data = make_raw_data(["u1"])  # default txat has no failures
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        for col in ["first_failure_day", "last_failure_day", "failure_recency", "final_3days_failures"]:
            assert result[col].iloc[0] == 0, f"Expected {col}=0 for user with no failures"

    def test_failure_recency_is_normalized(self):
        """Failure on last day (13) → failure_recency=1.0."""
        txat = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t0", "transaction_time": "1067-01-01",
             "failure_code": None, "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-14",  # day 13
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])
        data = make_raw_data(["u1"])
        data["transactions"] = txat
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert abs(result["failure_recency"].iloc[0] - 1.0) < 1e-6


class TestSubscriptionPlanAndCountry:

    def test_subscription_plan_ord_values(self):
        """Basic=0, Creator=1, Pro=2, Ultimate=3."""
        plan_map = {
            "Higgsfield Basic": 0,
            "Higgsfield Creator": 1,
            "Higgsfield Pro": 2,
            "Higgsfield Ultimate": 3,
        }
        for plan, expected in plan_map.items():
            data = make_raw_data(["u1"])
            data["properties"].loc[0, "subscription_plan"] = plan
            ext = StaticFeatureExtractor()
            ext.fit(data)
            result = ext.transform(data)
            assert result["subscription_plan_ord"].iloc[0] == expected, plan

    def test_unknown_plan_gets_minus_one(self):
        data = make_raw_data(["u1"])
        data["properties"].loc[0, "subscription_plan"] = "Higgsfield Ghost"
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["subscription_plan_ord"].iloc[0] == -1

    def test_country_freq_seen_country_positive(self):
        """Country that appears in training data should get a positive frequency."""
        data = make_raw_data(["u1", "u2"])
        data["properties"]["country_code"] = "US"
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["country_freq"].iloc[0] > 0.0

    def test_country_freq_unseen_country_zero(self):
        """Country not in training set should get frequency=0."""
        train_data = make_raw_data(["u1"])
        train_data["properties"].loc[0, "country_code"] = "US"
        ext = StaticFeatureExtractor()
        ext.fit(train_data)

        # Inference on user from a country not in training
        infer_data = make_raw_data(["u2"])
        infer_data["properties"].loc[0, "country_code"] = "ZZ"
        result = ext.transform(infer_data)
        assert result["country_freq"].iloc[0] == 0.0

    def test_plan_and_country_in_output_columns(self):
        data = make_raw_data(["u1"])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert "subscription_plan_ord" in result.columns
        assert "country_freq" in result.columns


class TestEngagementAtFailure:

    def _make_txat_with_failure(self, user_id: str, fail_date: str) -> pd.DataFrame:
        return pd.DataFrame([
            {"user_id": user_id, "transaction_id": "t0", "transaction_time": fail_date,
             "failure_code": "card_declined", "card_country": "US",
             "billing_address_country": "US", "card_brand": "Visa",
             "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])

    def test_active_at_failure_when_gen_on_same_day(self):
        """Generation on the same day as failure → active_at_failure=1."""
        data = make_raw_data(["u1"])
        data["transactions"] = self._make_txat_with_failure("u1", "1067-01-05")
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-05",
             "status": "completed", "credit_cost": 10, "generation_type": "video"},
        ])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["active_at_failure"].iloc[0] == 1
        assert result["gens_on_last_fail_day"].iloc[0] == 1

    def test_inactive_at_failure_when_no_gens_nearby(self):
        """No generations near failure date → active_at_failure=0."""
        data = make_raw_data(["u1"])
        data["transactions"] = self._make_txat_with_failure("u1", "1067-01-10")
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 10, "generation_type": "video"},
        ])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["active_at_failure"].iloc[0] == 0
        assert result["gens_on_last_fail_day"].iloc[0] == 0

    def test_no_failures_gives_zeros(self):
        """User with no payment failures → all engagement-at-failure features = 0."""
        data = make_raw_data(["u1"])  # default txat has no failures
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["active_at_failure"].iloc[0] == 0
        assert result["gens_on_last_fail_day"].iloc[0] == 0
        assert result["gens_3d_around_last_fail"].iloc[0] == 0

    def test_interaction_plan_x_active_at_failure(self):
        """plan_x_active_at_failure = plan_ord × active_at_failure."""
        data = make_raw_data(["u1"])
        data["properties"].loc[0, "subscription_plan"] = "Higgsfield Ultimate"  # ord=3
        data["transactions"] = self._make_txat_with_failure("u1", "1067-01-05")
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-05",
             "status": "completed", "credit_cost": 10, "generation_type": "video"},
        ])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert result["plan_x_active_at_failure"].iloc[0] == 3  # 3 × 1


class TestZeroGenActivity:

    def test_user_with_no_generations_flagged(self):
        data = make_raw_data(["u1", "u2"])
        # Remove u2 from generations
        data["generations"] = data["generations"][data["generations"]["user_id"] != "u2"]
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data).set_index("user_id")
        assert result.loc["u1", "has_zero_gen_activity"] == 0
        assert result.loc["u2", "has_zero_gen_activity"] == 1

    def test_all_users_with_generations_zero(self):
        data = make_raw_data(["u1", "u2", "u3"])
        ext = StaticFeatureExtractor()
        ext.fit(data)
        result = ext.transform(data)
        assert (result["has_zero_gen_activity"] == 0).all()
