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
