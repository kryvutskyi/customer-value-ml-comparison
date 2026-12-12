"""Load the UCI Online Retail II file and clean it."""
from pathlib import Path

import pandas as pd

from . import config

DOWNLOAD_PAGE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"

# Short, consistent column names
RENAME = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}

# Postage, fees, discounts and staff adjustments: not products a customer chose (01, section 8)
NON_PRODUCT_CODES = ["POST", "M", "C2", "D", "ADJUST", "ADJUST2", "BANK CHARGES",
                     "CRUK", "DOT", "TEST001", "TEST002"]


def load_raw(path: Path = config.RAW_XLSX, use_cache: bool = True) -> pd.DataFrame:
    """Return all transactions from both yearly sheets as one table.

    The Excel file takes a minute or two to read, so the first call saves a
    copy in data/processed/ and later calls read that copy instead.
    """
    cache = config.PROCESSED / "transactions_raw.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download online_retail_II.xlsx from {DOWNLOAD_PAGE} "
            "and put it in data/raw/."
        )

    # The file has two sheets: 'Year 2009-2010' and 'Year 2010-2011'.
    sheets = pd.read_excel(path, sheet_name=None,
                           dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True).rename(columns=RENAME)

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning decisions from 01_data_checks.ipynb, section 8."""
    df = df.dropna(subset=["customer_id"])
    df = df.astype({"customer_id": "int64"})  
    
    df = df.drop_duplicates()

    is_cancel = df["invoice"].str.upper().str.startswith("C")
    df = df[~(is_cancel & (df["quantity"] > 0))]

    df = df[df["price"] > 0]
    df = df[~df["stock_code"].isin(NON_PRODUCT_CODES)]
    return df.reset_index(drop=True)

    