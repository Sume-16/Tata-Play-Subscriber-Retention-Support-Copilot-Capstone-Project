# features.py - shared feature building, used by churn_model.py (Part B) and copilot.py (Part D)

import pandas as pd

AS_OF = pd.Timestamp("2026-03-31")

NUM_COLS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
            "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
            "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM_COLS + CAT_COLS


def add_recharge_features(subs, recharges):
    """Add n_success_6m, n_failed_6m and recency_days (as of 2026-03-31) to a subscribers table.

    Subscribers with no recharge rows get 0 for both counts; recency_days stays missing
    when there is no successful recharge.
    """
    rc = recharges.copy()
    rc["recharge_date"] = pd.to_datetime(rc["recharge_date"])
    rc = rc[rc["recharge_date"] <= AS_OF]
    success = rc[rc["status"] == "success"]
    failed = rc[rc["status"] == "failed"]

    feats = pd.DataFrame({
        "n_success_6m": success.groupby("subscriber_id").size(),
        "n_failed_6m": failed.groupby("subscriber_id").size(),
        "recency_days": (AS_OF - success.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    data = subs.merge(feats, left_on="subscriber_id", right_index=True, how="left")
    data[["n_success_6m", "n_failed_6m"]] = data[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return data