"""Tests for clean(): one test per rule in 01_data_checks.ipynb, section 8."""
import pandas as pd

from src.data import NON_PRODUCT_CODES, clean


def make_df(*changes):
    """Build a tiny transactions table: one valid row per dict, with the dict's values swapped in.

    Each row gets its own invoice number so rows are never accidental duplicates.
    """
    rows = []
    for i, change in enumerate(changes):
        row = {
            "invoice": str(500000 + i),
            "stock_code": "85123A",
            "description": "WHITE HANGING HEART T-LIGHT HOLDER",
            "quantity": 6,
            "invoice_date": pd.Timestamp("2010-01-04 10:00"),
            "price": 2.55,
            "customer_id": 12345.0,
            "country": "United Kingdom",
        }
        row.update(change)
        rows.append(row)
    return pd.DataFrame(rows)


def test_valid_row_is_kept():
    assert len(clean(make_df({}))) == 1


def test_drops_missing_customer_id_and_makes_it_int():
    out = clean(make_df({}, {"customer_id": None}))
    assert len(out) == 1
    assert out["customer_id"].dtype == "int64"


def test_drops_exact_duplicates_only():
    out = clean(make_df(
        {"invoice": "1"},
        {"invoice": "1"},                  # identical copy -> dropped
        {"invoice": "1", "quantity": 2},   # same item, different quantity -> kept
    ))
    assert len(out) == 2


def test_keeps_normal_cancellation_drops_positive_one():
    out = clean(make_df(
        {"invoice": "C1", "quantity": -6},  # normal cancellation -> kept as negative revenue
        {"invoice": "C2", "quantity": 6},   # cancellation with positive quantity -> dropped
    ))
    assert out["invoice"].tolist() == ["C1"]


def test_drops_zero_and_negative_price():
    out = clean(make_df({"price": 0}, {"price": -1}, {"price": 2.55}))
    assert out["price"].tolist() == [2.55]


def test_drops_non_product_codes_keeps_products():
    out = clean(make_df(*[{"stock_code": code} for code in NON_PRODUCT_CODES + ["PADS", "85123A"]]))
    assert out["stock_code"].tolist() == ["PADS", "85123A"]
