"""Tests for targets, features and time splits: no future data, windows don't overlap the next stage."""
import pandas as pd

from src import config
from src.features import FEATURES, build_table, make_features, make_target

CUTOFF = pd.Timestamp("2011-01-01")
DAY = pd.Timedelta(days=1)


def tx(customer_id, date, quantity=1, price=10.0, invoice="500000"):
    return {"invoice": invoice, "customer_id": customer_id, "invoice_date": pd.Timestamp(date),
            "quantity": quantity, "price": price}


def target(*rows):
    return make_target(pd.DataFrame(rows), CUTOFF).set_index("customer_id")["target_spend_next_90d"]


def test_only_customers_with_a_purchase_before_cutoff():
    y = target(
        tx(1, CUTOFF - DAY),                                    # existing customer
        tx(2, CUTOFF + DAY),                                    # new customer -> no row
        tx(3, CUTOFF - DAY, quantity=-1, invoice="C1"),         # only a cancellation -> no row
    )
    assert y.index.tolist() == [1]


def test_window_starts_at_cutoff_and_ends_before_90_days():
    end = CUTOFF + pd.Timedelta(days=config.HORIZON_DAYS)
    y = target(
        tx(1, CUTOFF - DAY, price=1000),               # before cut-off: feature data, not target
        tx(1, CUTOFF, price=10),                       # first moment of the window -> counted
        tx(1, end - pd.Timedelta(minutes=1), price=5), # last minute of the window -> counted
        tx(1, end, price=1000),                        # first moment after the window -> not counted
    )
    assert y[1] == 15


def test_no_purchase_in_window_is_zero():
    assert target(tx(1, CUTOFF - DAY))[1] == 0


def test_net_spend_and_clipped_at_zero():
    y = target(
        tx(1, CUTOFF - DAY), tx(1, CUTOFF + DAY, quantity=3), tx(1, CUTOFF + DAY, quantity=-1, invoice="C1"),
        tx(2, CUTOFF - DAY), tx(2, CUTOFF + DAY, quantity=-5, invoice="C2"),   # only a refund
    )
    assert y[1] == 20
    assert y[2] == 0


def test_every_target_window_ends_before_next_stage():
    horizon = pd.Timedelta(days=config.HORIZON_DAYS)
    stages = config.TRAIN_CUTOFFS + [config.VALID_CUTOFF, config.TEST_CUTOFF]
    assert stages == sorted(stages)
    for cutoff in config.TRAIN_CUTOFFS:
        assert cutoff + horizon <= config.VALID_CUTOFF
    assert config.VALID_CUTOFF + horizon <= config.TEST_CUTOFF
    assert config.TEST_CUTOFF + horizon <= config.DATA_END


# ---------- features ----------


def features(*rows):
    return make_features(pd.DataFrame(rows), CUTOFF).set_index("customer_id")


def test_features_ignore_rows_on_or_after_cutoff():
    history = [tx(1, CUTOFF - 10 * DAY, invoice="1"), tx(1, CUTOFF - 5 * DAY, invoice="2")]
    future = [tx(1, CUTOFF, price=999, invoice="3"), tx(1, CUTOFF + DAY, invoice="C4", quantity=-1)]
    pd.testing.assert_frame_equal(features(*history), features(*history, *future))


def test_same_customers_as_target():
    rows = [tx(1, CUTOFF - DAY), tx(2, CUTOFF + DAY), tx(3, CUTOFF - DAY, quantity=-1, invoice="C1"),
            tx(4, CUTOFF - 300 * DAY)]
    df = pd.DataFrame(rows)
    assert make_features(df, CUTOFF)["customer_id"].tolist() == make_target(df, CUTOFF)["customer_id"].tolist()


def test_window_counts_and_spend():
    f = features(
        tx(1, CUTOFF - 200 * DAY, invoice="1"),               # outside 180 days -> only tenure sees it
        tx(1, CUTOFF - 100 * DAY, invoice="2", quantity=2),   # in 180-day window
        tx(1, CUTOFF - 30 * DAY, invoice="3", quantity=4),    # in both windows
        tx(1, CUTOFF - 30 * DAY, invoice="3", quantity=1),    # same invoice -> still one order
    ).loc[1]
    assert (f["orders_last_180d"], f["spend_last_180d"]) == (2, 70)
    assert (f["orders_last_90d"], f["spend_last_90d"]) == (1, 50)
    assert f["avg_order_value"] == 35
    assert (f["recency_days"], f["tenure_days"]) == (30, 180)   # tenure 200 capped at 180


def test_days_between_orders():
    f = features(
        tx(1, CUTOFF - 100 * DAY, invoice="1"), tx(1, CUTOFF - 60 * DAY, invoice="2"),
        tx(1, CUTOFF - 20 * DAY, invoice="3"),
        tx(2, CUTOFF - 20 * DAY, invoice="4"),                 # one order -> no gap
    )
    assert f.loc[1, "mean_days_between_orders"] == 40
    assert f.loc[2, "mean_days_between_orders"] == 180


def test_cancel_rate_and_inactive_customer():
    f = features(
        tx(1, CUTOFF - 20 * DAY, invoice="1", quantity=10),             # bought £100
        tx(1, CUTOFF - 10 * DAY, invoice="C2", quantity=-2),            # cancelled £20
        tx(2, CUTOFF - 300 * DAY, invoice="3"),                         # nothing in the window
        tx(2, CUTOFF - 10 * DAY, invoice="C4", quantity=-5),            # refund of an old order only
    )
    assert f.loc[1, "cancel_rate"] == 0.2
    assert f.loc[1, "n_cancellations"] == 1
    assert f.loc[2, "orders_last_180d"] == 0
    assert f.loc[2, "avg_order_value"] == 0
    assert f.loc[2, "recency_days"] == 180


def test_build_table_stacks_cutoffs_without_gaps():
    later = CUTOFF + 30 * DAY
    df = pd.DataFrame([tx(1, CUTOFF - DAY), tx(2, CUTOFF + DAY), tx(1, later + DAY)])
    table = build_table(df, [CUTOFF, later])
    assert len(table) == 3                         # customer 1 at both cut-offs, customer 2 only at the later one
    assert not table.isna().any().any()


def test_buy_target_means_net_spend_above_zero():
    df = pd.DataFrame([
        tx(1, CUTOFF - DAY), tx(1, CUTOFF + DAY),                                          # bought -> 1
        tx(2, CUTOFF - DAY),                                                               # nothing -> 0
        tx(3, CUTOFF - DAY), tx(3, CUTOFF + DAY), tx(3, CUTOFF + DAY, quantity=-1, invoice="C1"),  # cancelled all -> 0
    ])
    y = make_target(df, CUTOFF).set_index("customer_id")["target_buy_next_90d"]
    assert y.to_dict() == {1: 1, 2: 0, 3: 0}


def test_feature_list_matches_features_and_excludes_targets():
    df = pd.DataFrame([tx(1, CUTOFF - DAY), tx(1, CUTOFF + DAY)])
    feature_cols = [c for c in make_features(df, CUTOFF).columns if c not in ("customer_id", "cutoff")]
    assert sorted(feature_cols) == sorted(FEATURES)
    assert not any(c.startswith("target_") for c in FEATURES)
