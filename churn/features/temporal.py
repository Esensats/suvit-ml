"""
Temporal feature builder.

Produces two outputs per call:

1. Hand-crafted temporal features (interpretable scalars):
   week1/week2 ratio, trend slope, activity gaps, peak day, country-switch
   velocity — all directly usable by any downstream model.

2. Dense 3-D matrices of shape (N_users, N_days, N_features) for each
   event stream (generations, transactions, purchases), which feed the VAE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn.config import TemporalConfig
from churn.protocols import RawData


_DAY_COL = "rel_day"


def _relative_day(df: pd.DataFrame, time_col: str, user_col: str = "user_id") -> pd.DataFrame:
    """Add a 0-based day column relative to each user's first event."""
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    first = df.groupby(user_col)[time_col].transform("min")
    df[_DAY_COL] = (df[time_col] - first).dt.days.clip(0, 13).fillna(0).astype(int)
    return df


class TemporalFeatureExtractor:
    """
    Builds hand-crafted temporal scalars (trend, gaps, week1/week2 ratios, etc.)
    Implements FeatureExtractor — no fit state needed, but kept for interface uniformity.
    """

    def __init__(self, config: TemporalConfig | None = None) -> None:
        self._cfg = config or TemporalConfig()

    def fit(self, data: RawData, labels: pd.Series | None = None) -> TemporalFeatureExtractor:
        return self  # stateless

    def transform(self, data: RawData) -> pd.DataFrame:
        users = data["users"][["user_id"]].copy()
        feat = users.copy()
        feat = feat.merge(self._gen_temporal(data["generations"]),    on="user_id", how="left")
        feat = feat.merge(self._tx_temporal(data["transactions"]),    on="user_id", how="left")
        feat = feat.merge(self._purch_temporal(data["purchases"]),    on="user_id", how="left")
        return feat.fillna(0)

    # ------------------------------------------------------------------
    # Generations
    # ------------------------------------------------------------------

    def _gen_temporal(self, gen: pd.DataFrame) -> pd.DataFrame:
        if gen.empty:
            return pd.DataFrame(columns=["user_id"])

        g = _relative_day(gen, "created_at")
        g["is_completed"] = (g["status"] == "completed").astype(int)
        g["is_failed"]    = (g["status"] == "failed").astype(int)
        g["credit_cost"]  = pd.to_numeric(g.get("credit_cost", 0), errors="coerce").fillna(0)

        daily = g.groupby(["user_id", _DAY_COL]).agg(
            gen_count=("generation_id", "count"),
            gen_completed=("is_completed", "sum"),
            gen_failed=("is_failed", "sum"),
            gen_credits=("credit_cost", "sum"),
        ).reset_index()

        return self._week_features(daily, "user_id", _DAY_COL, "gen_count", prefix="gen")

    # ------------------------------------------------------------------
    # Transaction attempts
    # ------------------------------------------------------------------

    def _tx_temporal(self, txat: pd.DataFrame) -> pd.DataFrame:
        if txat.empty:
            return pd.DataFrame(columns=["user_id"])

        t = _relative_day(txat, "transaction_time")
        t["is_failed"]  = t["failure_code"].notna().astype(int)
        t["is_mismatch"] = (t["billing_address_country"] != t["card_country"]).astype(int)
        t["amount"]     = pd.to_numeric(t.get("amount_in_usd", 0), errors="coerce").fillna(0)

        daily = t.groupby(["user_id", _DAY_COL]).agg(
            tx_attempts=("transaction_id", "count"),
            tx_failed=("is_failed", "sum"),
            tx_amount=("amount", "sum"),
            tx_mismatch=("is_mismatch", "sum"),
        ).reset_index()

        feat = self._week_features(daily, "user_id", _DAY_COL, "tx_attempts", prefix="tx")

        # Country/card switching velocity: distinct countries per unit time
        region_feat = t.groupby("user_id").agg(
            tx_distinct_card_countries=("card_country", "nunique"),
            tx_distinct_billing_countries=("billing_address_country", "nunique"),
            tx_card_switch=("card_brand", lambda x: int(x.nunique() > 1)),
        ).reset_index()

        return feat.merge(region_feat, on="user_id", how="left")

    # ------------------------------------------------------------------
    # Purchases
    # ------------------------------------------------------------------

    def _purch_temporal(self, purch: pd.DataFrame) -> pd.DataFrame:
        if purch.empty:
            return pd.DataFrame(columns=["user_id"])

        p = _relative_day(purch, "purchase_time")
        p["amount"] = pd.to_numeric(p.get("purchase_amount_dollars", 0), errors="coerce").fillna(0)

        daily = p.groupby(["user_id", _DAY_COL]).agg(
            purch_count=("transaction_id", "count"),
            purch_spend=("amount", "sum"),
        ).reset_index()

        return self._week_features(daily, "user_id", _DAY_COL, "purch_count", prefix="purch")

    # ------------------------------------------------------------------
    # Shared temporal scalar derivation
    # ------------------------------------------------------------------

    @staticmethod
    def _week_features(
        daily: pd.DataFrame,
        user_col: str,
        day_col: str,
        value_col: str,
        prefix: str,
    ) -> pd.DataFrame:
        """
        From a per-(user, day) table, derive:
          - week1_sum, week2_sum, week1_week2_ratio (activity trend)
          - first_active_day, last_active_day, days_active
          - peak_day (day of maximum activity)
          - mean_daily_gap (regularity)
        """
        out = []
        for user_id, grp in daily.groupby(user_col):
            grp = grp.sort_values(day_col)
            days   = grp[day_col].values
            values = grp[value_col].values

            week1 = float(values[days < 7].sum())
            week2 = float(values[days >= 7].sum())
            ratio = week2 / (week1 + 1e-6)

            active_days = len(days)
            first_day   = int(days.min()) if len(days) else 0
            last_day    = int(days.max()) if len(days) else 0
            peak_day    = int(days[values.argmax()]) if len(days) else 0

            if active_days > 1:
                gaps = np.diff(np.sort(days))
                mean_gap = float(gaps.mean())
            else:
                mean_gap = 0.0

            out.append({
                user_col:                        user_id,
                f"{prefix}_week1":               week1,
                f"{prefix}_week2":               week2,
                f"{prefix}_week1_week2_ratio":   ratio,
                f"{prefix}_days_active":         active_days,
                f"{prefix}_first_active_day":    first_day,
                f"{prefix}_last_active_day":     last_day,
                f"{prefix}_peak_day":            peak_day,
                f"{prefix}_mean_daily_gap":      mean_gap,
            })

        return pd.DataFrame(out) if out else pd.DataFrame(columns=[user_col])


class TemporalMatrixBuilder:
    """
    Builds dense (N_users, N_days, N_features) matrices per event stream
    for the VAE encoder.

    Streams:
      - generations:   [count, completed, failed, credits, n_types]    → 14×5
      - transactions:  [attempts, failed, amount, mismatch, is_prepaid] → 14×5
      - purchases:     [count, spend]                                   → 14×2
    All zero-padded; user ordering is fixed and returned alongside the array.
    """

    N_DAYS = 14

    GEN_COLS  = ["gen_count", "gen_completed", "gen_failed", "gen_credits", "gen_types"]
    TX_COLS   = ["tx_attempts", "tx_failed", "tx_amount", "tx_mismatch", "tx_prepaid"]
    PURCH_COLS = ["purch_count", "purch_spend"]

    def fit(self, data: RawData) -> TemporalMatrixBuilder:
        return self  # stateless

    def transform(self, data: RawData) -> tuple[np.ndarray, list[str]]:
        """
        Returns (matrix, user_ids) where matrix has shape
        (N_users, N_days, N_gen_features + N_tx_features + N_purch_features).
        """
        user_ids = data["users"]["user_id"].tolist()

        gen_mat   = self._build_gen_matrix(data["generations"], user_ids)
        tx_mat    = self._build_tx_matrix(data["transactions"], user_ids)
        purch_mat = self._build_purch_matrix(data["purchases"], user_ids)

        combined = np.concatenate([gen_mat, tx_mat, purch_mat], axis=2)  # (N, 14, 12)
        return combined, user_ids

    @property
    def n_features(self) -> int:
        return len(self.GEN_COLS) + len(self.TX_COLS) + len(self.PURCH_COLS)

    # ------------------------------------------------------------------

    def _build_gen_matrix(self, gen: pd.DataFrame, user_ids: list[str]) -> np.ndarray:
        mat = np.zeros((len(user_ids), self.N_DAYS, len(self.GEN_COLS)), dtype=np.float32)
        if gen.empty:
            return mat

        g = _relative_day(gen, "created_at")
        g["gen_count"]     = 1
        g["gen_completed"] = (g["status"] == "completed").astype(float)
        g["gen_failed"]    = (g["status"] == "failed").astype(float)
        g["gen_credits"]   = pd.to_numeric(g.get("credit_cost", 0), errors="coerce").fillna(0)
        g["gen_types"]     = 1  # will be nunique in agg below

        daily = g.groupby(["user_id", _DAY_COL]).agg(
            gen_count=("gen_count", "sum"),
            gen_completed=("gen_completed", "sum"),
            gen_failed=("gen_failed", "sum"),
            gen_credits=("gen_credits", "sum"),
            gen_types=("generation_type", "nunique"),
        ).reset_index()

        return self._fill_matrix(mat, daily, user_ids, self.GEN_COLS)

    def _build_tx_matrix(self, txat: pd.DataFrame, user_ids: list[str]) -> np.ndarray:
        mat = np.zeros((len(user_ids), self.N_DAYS, len(self.TX_COLS)), dtype=np.float32)
        if txat.empty:
            return mat

        t = _relative_day(txat, "transaction_time")
        t["tx_attempts"] = 1
        t["tx_failed"]   = t["failure_code"].notna().astype(float)
        t["tx_amount"]   = pd.to_numeric(t.get("amount_in_usd", 0), errors="coerce").fillna(0)
        t["tx_mismatch"] = (t["billing_address_country"] != t["card_country"]).astype(float)
        t["tx_prepaid"]  = t.get("is_prepaid", False).eq(True).astype(float)

        daily = t.groupby(["user_id", _DAY_COL]).agg(
            tx_attempts=("tx_attempts", "sum"),
            tx_failed=("tx_failed", "sum"),
            tx_amount=("tx_amount", "sum"),
            tx_mismatch=("tx_mismatch", "sum"),
            tx_prepaid=("tx_prepaid", "max"),
        ).reset_index()

        return self._fill_matrix(mat, daily, user_ids, self.TX_COLS)

    def _build_purch_matrix(self, purch: pd.DataFrame, user_ids: list[str]) -> np.ndarray:
        mat = np.zeros((len(user_ids), self.N_DAYS, len(self.PURCH_COLS)), dtype=np.float32)
        if purch.empty:
            return mat

        p = _relative_day(purch, "purchase_time")
        p["purch_count"] = 1
        p["purch_spend"] = pd.to_numeric(
            p.get("purchase_amount_dollars", 0), errors="coerce"
        ).fillna(0)

        daily = p.groupby(["user_id", _DAY_COL]).agg(
            purch_count=("purch_count", "sum"),
            purch_spend=("purch_spend", "sum"),
        ).reset_index()

        return self._fill_matrix(mat, daily, user_ids, self.PURCH_COLS)

    @staticmethod
    def _fill_matrix(
        mat: np.ndarray,
        daily: pd.DataFrame,
        user_ids: list[str],
        feature_cols: list[str],
    ) -> np.ndarray:
        uid_index = {uid: i for i, uid in enumerate(user_ids)}
        for row in daily.itertuples(index=False):
            uid = row.user_id
            if uid not in uid_index:
                continue
            i   = uid_index[uid]
            day = int(getattr(row, _DAY_COL))
            for j, col in enumerate(feature_cols):
                mat[i, day, j] = float(getattr(row, col, 0))
        return mat
