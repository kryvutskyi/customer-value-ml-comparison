"""Customer targets and features at a cut-off date."""
import pandas as pd

from . import config

# The model inputs, in one fixed list. Notebooks import this instead of "every other column",
# so a new target column can never slip in as a feature.
FEATURES = ["recency_days", "tenure_days", "orders_last_90d", "spend_last_90d", "orders_last_180d",
            "spend_last_180d", "avg_order_value", "mean_days_between_orders", "cancel_rate", "n_cancellations"]

# Linear models drop the 90-day pair: it repeats the 180-day pair (max VIF 9.7 -> 3.0 without it),
# which makes linear coefficients unstable. Trees keep all features (collinearity doesn't hurt them).
LINEAR_FEATURES = [f for f in FEATURES if f not in ("orders_last_90d", "spend_last_90d")]


def make_target(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """One row per existing customer at the cut-off, with the two targets for the next 90 days.

    Existing customer = at least one purchase (not a cancellation) before the cut-off.
    Target window = [cutoff, cutoff + 90 days).
    - target_spend_next_90d: net spend, clipped at 0 (a window with only refunds of older
      orders is no future value for the retention budget).
    - target_buy_next_90d: 1 if net spend > 0. Same definition as the spend target,
      so P(buy) x spend-if-buying adds up exactly in the two-step method.
    Expects the output of data.clean().
    """
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=config.HORIZON_DAYS)
    is_cancel = df["invoice"].str.upper().str.startswith("C")

    customers = sorted(df.loc[(df["invoice_date"] < cutoff) & ~is_cancel, "customer_id"].unique())
    window = df[(df["invoice_date"] >= cutoff) & (df["invoice_date"] < end)]
    spend = (window["quantity"] * window["price"]).groupby(window["customer_id"]).sum()

    out = pd.DataFrame({"customer_id": customers, "cutoff": cutoff})
    out["target_spend_next_90d"] = out["customer_id"].map(spend).fillna(0).clip(lower=0)
    out["target_buy_next_90d"] = (out["target_spend_next_90d"] > 0).astype(int)
    return out


def make_features(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """One row per existing customer at the cut-off, using only transactions before it.

    Every feature looks back at most config.FEATURE_DAYS (180) days, so it means the same
    at every cut-off. Same customers as make_target(). Expects the output of data.clean().
    """
    cutoff = pd.Timestamp(cutoff)
    days = config.FEATURE_DAYS
    past = df[df["invoice_date"] < cutoff].assign(
        revenue=lambda d: d["quantity"] * d["price"],
        is_cancel=lambda d: d["invoice"].str.upper().str.startswith("C"),
    )
    buys = past[~past["is_cancel"]]

    # Recency and tenure use all history, capped at the window length
    first_last = buys.groupby("customer_id")["invoice_date"].agg(["min", "max"])
    out = pd.DataFrame(index=first_last.index)
    out["recency_days"] = (cutoff - first_last["max"]).dt.days.clip(upper=days)
    out["tenure_days"] = (cutoff - first_last["min"]).dt.days.clip(upper=days)

    # Activity in the last 90 and last 180 days (net spend includes cancellations).
    # 180 runs last, so `recent` is the 180-day window for the features below.
    for window_days in (90, days):
        recent = past[past["invoice_date"] >= cutoff - pd.Timedelta(days=window_days)]
        recent_buys = recent[~recent["is_cancel"]]
        out[f"orders_last_{window_days}d"] = recent_buys.groupby("customer_id")["invoice"].nunique()
        out[f"spend_last_{window_days}d"] = recent.groupby("customer_id")["revenue"].sum()

    # Order size, timing and returns within the 180-day window
    recent_cancels = recent[recent["is_cancel"]]
    bought = recent_buys.groupby("customer_id")["revenue"].sum()
    cancelled = -recent_cancels.groupby("customer_id")["revenue"].sum()
    orders = out[f"orders_last_{days}d"]

    out["avg_order_value"] = bought / orders
    span = recent_buys.groupby("customer_id")["invoice_date"].agg(lambda s: (s.max() - s.min()).days)
    # Fewer than 2 orders in the window: no gap to measure, so use the window length ("no repeat")
    out["mean_days_between_orders"] = (span / (orders - 1)).where(orders >= 2, days)
    # Cancelled value can exceed purchases in the window (refunds of older orders), so cap at 1
    out["cancel_rate"] = (cancelled / bought).clip(upper=1)
    out["n_cancellations"] = recent_cancels.groupby("customer_id")["invoice"].nunique()

    # Customers with no activity in a window get 0 for counts, spend, order value and cancel rate
    out = out.fillna(0)
    return out.reset_index().assign(cutoff=cutoff)


def build_table(df: pd.DataFrame, cutoffs) -> pd.DataFrame:
    """Features and target for every customer at each cut-off, stacked into one table."""
    return pd.concat(
        [make_features(df, c).merge(make_target(df, c), on=["customer_id", "cutoff"]) for c in cutoffs],
        ignore_index=True,
    )
