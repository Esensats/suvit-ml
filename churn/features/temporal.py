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


def _week_sums(
    daily: pd.DataFrame,
    user_col: str,
    day_col: str,
    cols: list[str],
) -> pd.DataFrame:
    """
    Compute week1 (days 0-6) and week2 (days 7-13) sums for multiple columns.
    Returns a DataFrame indexed by user_col with columns {col}_week1, {col}_week2.
    """
    mask_w1 = daily[day_col] < 7
    mask_w2 = daily[day_col] >= 7
    w1 = (daily[mask_w1].groupby(user_col)[cols].sum()
          .rename(columns={c: f"{c}_week1" for c in cols}))
    w2 = (daily[mask_w2].groupby(user_col)[cols].sum()
          .rename(columns={c: f"{c}_week2" for c in cols}))
    return w1.join(w2, how="outer").reset_index()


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
        feat = feat.merge(self._gen_temporal(data["generations"]),  on="user_id", how="left")
        feat = feat.merge(self._tx_temporal(data["transactions"]),  on="user_id", how="left")
        feat = feat.merge(self._purch_temporal(data["purchases"]),  on="user_id", how="left")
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

        feat = _week_features(daily, "user_id", _DAY_COL, "gen_count", prefix="gen")

        # Weekly breakdowns for failure and credit sub-streams
        extra_w = _week_sums(daily, "user_id", _DAY_COL,
                             ["gen_failed", "gen_completed", "gen_credits"])
        feat = feat.merge(extra_w, on="user_id", how="left")

        # Aggregate rate features (whole-window)
        totals = daily.groupby("user_id").agg(
            _n=("gen_count", "sum"),
            _comp=("gen_completed", "sum"),
            _fail=("gen_failed", "sum"),
            _cred=("gen_credits", "sum"),
        ).reset_index()
        totals["gen_completion_rate"] = totals["_comp"] / totals["_n"].clip(lower=1)
        totals["gen_fail_rate"]       = totals["_fail"] / totals["_n"].clip(lower=1)
        totals["gen_avg_credits"]     = totals["_cred"] / totals["_n"].clip(lower=1)
        feat = feat.merge(
            totals[["user_id", "gen_completion_rate", "gen_fail_rate", "gen_avg_credits"]],
            on="user_id", how="left",
        )

        # Generation-type diversity
        type_stats = g.groupby("user_id").agg(
            gen_n_distinct_types=("generation_type", "nunique"),
            _total=("generation_id", "count"),
        ).reset_index()
        # Fraction of video and image generations (hard-coded known types)
        for gtype in ("video", "image"):
            mask = g["generation_type"] == gtype
            counts = (
                g[mask].groupby("user_id").size()
                .rename(f"_cnt_{gtype}")
                .reset_index()
            )
            type_stats = type_stats.merge(counts, on="user_id", how="left")
            type_stats[f"_cnt_{gtype}"] = type_stats[f"_cnt_{gtype}"].fillna(0)
            type_stats[f"gen_pct_{gtype}"] = (
                type_stats[f"_cnt_{gtype}"] / type_stats["_total"].clip(lower=1)
            )
        keep_type = ["user_id", "gen_n_distinct_types", "gen_pct_video", "gen_pct_image"]
        feat = feat.merge(
            type_stats[[c for c in keep_type if c in type_stats.columns]],
            on="user_id", how="left",
        )

        # Credit-usage slope: OLS coefficient of credits ~ day (vectorised, no apply())
        # slope = (n·Σxy - Σx·Σy) / (n·Σx² - (Σx)²)
        # Positive slope → user spending more credits over time (engaged).
        # Negative slope → tapering off (leading indicator of vol_churn).
        s = daily.copy()
        s["_xy"] = s[_DAY_COL] * s["gen_credits"]
        s["_xx"] = s[_DAY_COL] ** 2
        slope_stats = s.groupby("user_id").agg(
            _n=(_DAY_COL,      "count"),
            _sx=(_DAY_COL,     "sum"),
            _sy=("gen_credits", "sum"),
            _sxy=("_xy",       "sum"),
            _sxx=("_xx",       "sum"),
        ).reset_index()
        denom = slope_stats["_n"] * slope_stats["_sxx"] - slope_stats["_sx"] ** 2
        slope_stats["gen_credit_slope"] = (
            (slope_stats["_n"] * slope_stats["_sxy"] - slope_stats["_sx"] * slope_stats["_sy"])
            / denom.clip(lower=1e-9)
        )
        feat = feat.merge(slope_stats[["user_id", "gen_credit_slope"]], on="user_id", how="left")

        return feat

    # ------------------------------------------------------------------
    # Transaction attempts
    # ------------------------------------------------------------------

    def _tx_temporal(self, txat: pd.DataFrame) -> pd.DataFrame:
        if txat.empty:
            return pd.DataFrame(columns=["user_id"])

        t = _relative_day(txat, "transaction_time")
        t["is_failed"]   = t["failure_code"].notna().astype(int)
        t["is_mismatch"] = (t["billing_address_country"] != t["card_country"]).astype(int)
        t["amount"]      = pd.to_numeric(t.get("amount_in_usd", 0), errors="coerce").fillna(0)

        daily = t.groupby(["user_id", _DAY_COL]).agg(
            tx_attempts=("transaction_id", "count"),
            tx_failed=("is_failed", "sum"),
            tx_amount=("amount", "sum"),
            tx_mismatch=("is_mismatch", "sum"),
        ).reset_index()

        feat = _week_features(daily, "user_id", _DAY_COL, "tx_attempts", prefix="tx")

        # Weekly breakdowns for failure and spend sub-streams
        extra_w = _week_sums(daily, "user_id", _DAY_COL, ["tx_failed", "tx_amount"])
        feat = feat.merge(extra_w, on="user_id", how="left")

        # Failure rates per week and spend trend
        feat["tx_fail_rate_week1"] = (
            feat["tx_failed_week1"] / (feat["tx_week1"] + 1e-6)
        )
        feat["tx_fail_rate_week2"] = (
            feat["tx_failed_week2"] / (feat["tx_week2"] + 1e-6)
        )
        feat["tx_amount_ratio"] = (
            feat["tx_amount_week2"] / (feat["tx_amount_week1"] + 1e-6)
        )

        # Country/card switching velocity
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
        p["amount"] = pd.to_numeric(
            p.get("purchase_amount_dollars", 0), errors="coerce"
        ).fillna(0)

        daily = p.groupby(["user_id", _DAY_COL]).agg(
            purch_count=("transaction_id", "count"),
            purch_spend=("amount", "sum"),
        ).reset_index()

        feat = _week_features(daily, "user_id", _DAY_COL, "purch_count", prefix="purch")

        # Weekly spend breakdown
        extra_w = _week_sums(daily, "user_id", _DAY_COL, ["purch_spend"])
        feat = feat.merge(extra_w, on="user_id", how="left")
        feat["purch_spend_ratio"] = (
            feat["purch_spend_week2"] / (feat["purch_spend_week1"] + 1e-6)
        )

        return feat


# ------------------------------------------------------------------
# Shared vectorised week-feature derivation (module-level function)
# ------------------------------------------------------------------

def _week_features(
    daily: pd.DataFrame,
    user_col: str,
    day_col: str,
    value_col: str,
    prefix: str,
) -> pd.DataFrame:
    """
    Vectorised computation of week1/week2 sums + activity scalars.

    From a per-(user, day) table derives:
      - week1_sum, week2_sum, week1_week2_ratio
      - days_active, first_active_day, last_active_day, peak_day
      - mean_daily_gap  (= (last-first)/(days-1), exact for uniform gaps)
    """
    if daily.empty:
        return pd.DataFrame(columns=[user_col])

    mask_w1 = daily[day_col] < 7
    mask_w2 = daily[day_col] >= 7

    w1 = (daily[mask_w1].groupby(user_col)[value_col].sum()
          .rename(f"{prefix}_week1"))
    w2 = (daily[mask_w2].groupby(user_col)[value_col].sum()
          .rename(f"{prefix}_week2"))

    core = daily.groupby(user_col).agg(
        **{
            f"{prefix}_days_active":      (day_col, "count"),
            f"{prefix}_first_active_day": (day_col, "min"),
            f"{prefix}_last_active_day":  (day_col, "max"),
        }
    )

    # Peak day: day with highest value per user (first occurrence for ties)
    peak_locs = daily.groupby(user_col)[value_col].idxmax()
    peak = (
        daily.loc[peak_locs, [user_col, day_col]]
        .set_index(user_col)[day_col]
        .rename(f"{prefix}_peak_day")
    )

    feat = pd.concat([w1, w2, core, peak], axis=1).reset_index()
    feat[f"{prefix}_week1"] = feat[f"{prefix}_week1"].fillna(0)
    feat[f"{prefix}_week2"] = feat[f"{prefix}_week2"].fillna(0)
    feat[f"{prefix}_week1_week2_ratio"] = (
        feat[f"{prefix}_week2"] / (feat[f"{prefix}_week1"] + 1e-6)
    )

    span = (feat[f"{prefix}_last_active_day"] - feat[f"{prefix}_first_active_day"])
    n    = feat[f"{prefix}_days_active"]
    feat[f"{prefix}_mean_daily_gap"] = np.where(n > 1, span / (n - 1), 0.0)

    return feat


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

    GEN_COLS   = ["gen_count", "gen_completed", "gen_failed", "gen_credits", "gen_types"]
    TX_COLS    = ["tx_attempts", "tx_failed", "tx_amount", "tx_mismatch", "tx_prepaid"]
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
