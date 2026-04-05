"""Shared test fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Minimal RawData helpers
# ---------------------------------------------------------------------------

def make_users(user_ids: list[str], labels: list[str] | None = None) -> pd.DataFrame:
    rows = [{"user_id": uid} for uid in user_ids]
    df = pd.DataFrame(rows)
    if labels:
        df["churn_status"] = labels
    return df


def make_properties(user_ids: list[str], sub_date: str = "1067-01-01") -> pd.DataFrame:
    return pd.DataFrame([
        {
            "user_id": uid,
            "subscription_plan": "Higgsfield Pro",
            "country_code": "US",
            "subscription_start_date": sub_date,
        }
        for uid in user_ids
    ])


def make_quiz(user_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "user_id": uid,
            "experience": "intermediate",
            "flow_type": "web",
            "usage_plan": "personal",
            "frustration": "quality",
            "first_feature": "video",
            "role": "creator",
            "source": "google",
            "team_size": "1",
        }
        for uid in user_ids
    ])


def make_purchases(user_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "user_id": uid,
            "transaction_id": f"p_{uid}",
            "purchase_time": "1067-01-01T00:00:00",
            "purchase_type": "Credits package",
            "purchase_amount_dollars": 9.99,
        }
        for uid in user_ids
    ])


def make_transactions(user_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "user_id": uid,
            "transaction_id": f"t_{uid}",
            "transaction_time": "1067-01-01T00:00:00",
            "failure_code": None,
            "card_country": "US",
            "billing_address_country": "US",
            "card_brand": "Visa",
            "is_prepaid": False,
            "is_virtual": False,
            "is_business": False,
            "amount_in_usd": 9.99,
        }
        for uid in user_ids
    ])


def make_generations(user_ids: list[str], n_per_user: int = 1) -> pd.DataFrame:
    rows = []
    for uid in user_ids:
        for i in range(n_per_user):
            rows.append({
                "user_id": uid,
                "generation_id": f"g_{uid}_{i}",
                "created_at": "1067-01-01T00:00:00",
                "completed_at": "1067-01-01T00:01:00",
                "failed_at": None,
                "status": "completed",
                "credit_cost": 10,
                "generation_type": "video",
                "resolution": "1080p",
                "aspect_ratio": "16:9",
                "duration": 5,
            })
    return pd.DataFrame(rows)


def make_raw_data(user_ids: list[str], labels: list[str] | None = None) -> dict:
    return {
        "users":        make_users(user_ids, labels),
        "properties":   make_properties(user_ids),
        "quiz":         make_quiz(user_ids),
        "purchases":    make_purchases(user_ids),
        "transactions": make_transactions(user_ids),
        "generations":  make_generations(user_ids),
    }
