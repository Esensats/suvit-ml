"""Unit tests for TemporalMatrixBuilder and TemporalFeatureExtractor."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.features.temporal import TemporalMatrixBuilder, TemporalFeatureExtractor, _relative_day
from tests.conftest import make_raw_data


# ---------------------------------------------------------------------------
# _relative_day helper
# ---------------------------------------------------------------------------

class TestRelativeDay:

    def test_same_day_is_zero(self):
        df = pd.DataFrame([
            {"user_id": "u1", "ts": "1067-01-01T00:00:00"},
            {"user_id": "u1", "ts": "1067-01-01T23:59:59"},
        ])
        result = _relative_day(df, "ts")
        assert (result["rel_day"] == 0).all()

    def test_second_day_is_one(self):
        df = pd.DataFrame([
            {"user_id": "u1", "ts": "1067-01-01T00:00:00"},
            {"user_id": "u1", "ts": "1067-01-02T00:00:00"},
        ])
        result = _relative_day(df, "ts")
        assert result["rel_day"].tolist() == [0, 1]

    def test_days_clipped_at_13(self):
        df = pd.DataFrame([
            {"user_id": "u1", "ts": "1067-01-01"},
            {"user_id": "u1", "ts": "1067-01-20"},  # day 19 → clipped to 13
        ])
        result = _relative_day(df, "ts")
        assert result["rel_day"].max() == 13

    def test_per_user_reset(self):
        """Day 0 is each user's own first event, not a global first."""
        df = pd.DataFrame([
            {"user_id": "u1", "ts": "1067-01-01"},
            {"user_id": "u1", "ts": "1067-01-03"},
            {"user_id": "u2", "ts": "1067-02-01"},  # different user, different base
            {"user_id": "u2", "ts": "1067-02-05"},
        ])
        result = _relative_day(df, "ts")
        u1 = result[result["user_id"] == "u1"]["rel_day"].tolist()
        u2 = result[result["user_id"] == "u2"]["rel_day"].tolist()
        assert u1 == [0, 2]
        assert u2 == [0, 4]


# ---------------------------------------------------------------------------
# TemporalMatrixBuilder
# ---------------------------------------------------------------------------

class TestTemporalMatrixBuilder:

    def test_output_shape(self):
        user_ids = ["u1", "u2", "u3"]
        data = make_raw_data(user_ids)
        builder = TemporalMatrixBuilder()
        mat, uids = builder.fit(data).transform(data)
        assert mat.shape == (3, 14, 12)
        assert uids == user_ids

    def test_uid_order_preserved(self):
        user_ids = ["u3", "u1", "u2"]
        data = make_raw_data(user_ids)
        builder = TemporalMatrixBuilder()
        _, uids = builder.fit(data).transform(data)
        assert uids == user_ids

    def test_gen_count_on_correct_day(self):
        """A generation on day 0 should fill mat[user, 0, gen_count_col]."""
        user_ids = ["u1"]
        data = make_raw_data(user_ids)
        # One generation on day 0, one on day 7
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01T00:00:00",
             "status": "completed", "credit_cost": 10, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g2", "created_at": "1067-01-01T06:00:00",
             "status": "failed",    "credit_cost":  0, "generation_type": "image"},
            {"user_id": "u1", "generation_id": "g3", "created_at": "1067-01-08T00:00:00",
             "status": "completed", "credit_cost":  5, "generation_type": "video"},
        ])

        builder = TemporalMatrixBuilder()
        mat, _ = builder.fit(data).transform(data)

        # GEN_COLS = [gen_count, gen_completed, gen_failed, gen_credits, gen_types] → indices 0-4
        GEN_COUNT = 0
        GEN_COMPLETED = 1
        GEN_FAILED = 2

        assert mat[0, 0, GEN_COUNT] == 2      # day 0: 2 generations
        assert mat[0, 0, GEN_COMPLETED] == 1  # day 0: 1 completed
        assert mat[0, 0, GEN_FAILED] == 1     # day 0: 1 failed
        assert mat[0, 7, GEN_COUNT] == 1      # day 7: 1 generation

    def test_tx_failed_on_correct_day(self):
        user_ids = ["u1"]
        data = make_raw_data(user_ids)
        data["transactions"] = pd.DataFrame([
            {"user_id": "u1", "transaction_id": "t1", "transaction_time": "1067-01-01",
             "failure_code": None,            "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 9.0},
            {"user_id": "u1", "transaction_id": "t2", "transaction_time": "1067-01-01",
             "failure_code": "card_declined", "card_country": "US", "billing_address_country": "US",
             "card_brand": "Visa", "is_prepaid": False, "is_virtual": False, "is_business": False, "amount_in_usd": 0.0},
        ])

        builder = TemporalMatrixBuilder()
        mat, _ = builder.fit(data).transform(data)

        # TX_COLS at index 5-9: [tx_attempts, tx_failed, tx_amount, tx_mismatch, tx_prepaid]
        TX_OFFSET = len(TemporalMatrixBuilder.GEN_COLS)  # 5
        TX_ATTEMPTS = TX_OFFSET + 0
        TX_FAILED   = TX_OFFSET + 1

        assert mat[0, 0, TX_ATTEMPTS] == 2
        assert mat[0, 0, TX_FAILED]   == 1

    def test_empty_generations_gives_zeros(self):
        user_ids = ["u1"]
        data = make_raw_data(user_ids)
        data["generations"] = pd.DataFrame(columns=data["generations"].columns)

        builder = TemporalMatrixBuilder()
        mat, _ = builder.fit(data).transform(data)

        gen_slice = mat[0, :, :len(TemporalMatrixBuilder.GEN_COLS)]
        assert (gen_slice == 0).all()

    def test_user_not_in_events_gives_zeros(self):
        """A user with no events at all should have an all-zero row."""
        data = make_raw_data(["u1", "u2"])
        # Remove all events for u2
        for key in ["generations", "transactions", "purchases"]:
            data[key] = data[key][data[key]["user_id"] != "u2"]

        builder = TemporalMatrixBuilder()
        mat, uids = builder.fit(data).transform(data)

        u2_idx = uids.index("u2")
        assert (mat[u2_idx] == 0).all()

    def test_n_features_constant(self):
        assert TemporalMatrixBuilder().n_features == 12


# ---------------------------------------------------------------------------
# TemporalFeatureExtractor
# ---------------------------------------------------------------------------

class TestVectorizedWeekFeatures:
    """Verify the vectorized _week_features produces the same values as the original loop."""

    def test_week1_sum_correct(self):
        daily = pd.DataFrame([
            {"user_id": "u1", "rel_day": 0, "val": 3},
            {"user_id": "u1", "rel_day": 6, "val": 2},  # still week1 (day 6 < 7)
            {"user_id": "u1", "rel_day": 7, "val": 5},  # week2
        ])
        from churn.features.temporal import _week_features
        feat = _week_features(daily, "user_id", "rel_day", "val", prefix="x")
        assert feat.set_index("user_id").loc["u1", "x_week1"] == 5.0
        assert feat.set_index("user_id").loc["u1", "x_week2"] == 5.0

    def test_mean_daily_gap_exact(self):
        """Active on days 0, 4, 8 → gaps are [4, 4] → mean_gap = (8-0)/(3-1) = 4."""
        daily = pd.DataFrame([
            {"user_id": "u1", "rel_day": 0, "val": 1},
            {"user_id": "u1", "rel_day": 4, "val": 1},
            {"user_id": "u1", "rel_day": 8, "val": 1},
        ])
        from churn.features.temporal import _week_features
        feat = _week_features(daily, "user_id", "rel_day", "val", prefix="x")
        assert feat.set_index("user_id").loc["u1", "x_mean_daily_gap"] == 4.0

    def test_single_day_mean_gap_is_zero(self):
        daily = pd.DataFrame([{"user_id": "u1", "rel_day": 5, "val": 10}])
        from churn.features.temporal import _week_features
        feat = _week_features(daily, "user_id", "rel_day", "val", prefix="x")
        assert feat.set_index("user_id").loc["u1", "x_mean_daily_gap"] == 0.0


class TestTemporalFeatureExtractor:

    def test_week1_week2_ratio_increasing_user(self):
        """User with more activity in week 2 should have ratio > 1."""
        user_ids = ["u1"]
        data = make_raw_data(user_ids)

        # 1 generation in week1, 5 in week2
        gens = []
        gens.append({"user_id": "u1", "generation_id": "g0", "created_at": "1067-01-01",
                     "status": "completed", "credit_cost": 10, "generation_type": "video"})
        for i in range(5):
            gens.append({
                "user_id": "u1", "generation_id": f"g{i+1}",
                "created_at": f"1067-01-{8+i:02d}",
                "status": "completed", "credit_cost": 10, "generation_type": "video",
            })
        data["generations"] = pd.DataFrame(gens)

        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        row = result[result["user_id"] == "u1"].iloc[0]
        assert row["gen_week1_week2_ratio"] > 1.0  # week2 (5) / week1 (1)

    def test_output_no_nulls(self):
        data = make_raw_data(["u1", "u2", "u3"])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert not result.isnull().any().any()

    def test_one_row_per_user(self):
        user_ids = ["u1", "u2", "u3"]
        data = make_raw_data(user_ids)
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert len(result) == 3
        assert set(result["user_id"]) == set(user_ids)

    def test_gen_fail_rate(self):
        """2 gens, 1 failed → gen_fail_rate=0.5, gen_completion_rate=0.5."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 10, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g2", "created_at": "1067-01-01",
             "status": "failed",    "credit_cost":  0, "generation_type": "image"},
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        row = result[result["user_id"] == "u1"].iloc[0]
        assert abs(row["gen_fail_rate"]       - 0.5) < 1e-6
        assert abs(row["gen_completion_rate"] - 0.5) < 1e-6

    def test_gen_failed_week1_week2(self):
        """Failure on day 2 (week1) and day 8 (week2) → gen_failed_week1=1, gen_failed_week2=1."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01",
             "status": "failed", "credit_cost": 0, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g2", "created_at": "1067-01-03",  # day 2
             "status": "failed", "credit_cost": 0, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g3", "created_at": "1067-01-09",  # day 8
             "status": "failed", "credit_cost": 0, "generation_type": "video"},
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        row = result[result["user_id"] == "u1"].iloc[0]
        assert row["gen_failed_week1"] == 2   # day 0 and day 2 both week1
        assert row["gen_failed_week2"] == 1   # day 8 is week2

    def test_tx_fail_rate_week_features_present(self):
        """tx_fail_rate_week1 and tx_fail_rate_week2 should be in the output."""
        data = make_raw_data(["u1"])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert "tx_fail_rate_week1" in result.columns
        assert "tx_fail_rate_week2" in result.columns
        assert "tx_amount_ratio" in result.columns

    def test_credit_slope_positive_for_increasing_usage(self):
        """User spending more credits on later days → positive slope."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 5,  "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g2", "created_at": "1067-01-08",
             "status": "completed", "credit_cost": 20, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g3", "created_at": "1067-01-14",
             "status": "completed", "credit_cost": 50, "generation_type": "video"},
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert result.loc[result["user_id"] == "u1", "gen_credit_slope"].iloc[0] > 0

    def test_credit_slope_negative_for_decreasing_usage(self):
        """User spending fewer credits on later days → negative slope."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": "g1", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 50, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g2", "created_at": "1067-01-08",
             "status": "completed", "credit_cost": 20, "generation_type": "video"},
            {"user_id": "u1", "generation_id": "g3", "created_at": "1067-01-14",
             "status": "completed", "credit_cost": 5,  "generation_type": "video"},
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert result.loc[result["user_id"] == "u1", "gen_credit_slope"].iloc[0] < 0

    def test_credit_slope_column_present(self):
        data = make_raw_data(["u1"])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert "gen_credit_slope" in result.columns

    def test_gen_diversity_columns_present(self):
        data = make_raw_data(["u1"])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert "gen_n_distinct_types" in result.columns
        assert "gen_pct_video" in result.columns
        assert "gen_pct_image" in result.columns

    def test_gen_pct_video_correct(self):
        """3 video + 1 image → pct_video=0.75, pct_image=0.25."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": f"g{i}", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 10,
             "generation_type": "video" if i < 3 else "image"}
            for i in range(4)
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        row = result[result["user_id"] == "u1"].iloc[0]
        assert abs(row["gen_pct_video"] - 0.75) < 1e-6
        assert abs(row["gen_pct_image"] - 0.25) < 1e-6

    def test_gen_n_distinct_types_single(self):
        """All video generations → n_distinct_types=1."""
        data = make_raw_data(["u1"])
        data["generations"] = pd.DataFrame([
            {"user_id": "u1", "generation_id": f"g{i}", "created_at": "1067-01-01",
             "status": "completed", "credit_cost": 10, "generation_type": "video"}
            for i in range(5)
        ])
        ext = TemporalFeatureExtractor()
        result = ext.transform(data)
        assert result[result["user_id"] == "u1"]["gen_n_distinct_types"].iloc[0] == 1
