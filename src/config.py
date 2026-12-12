"""Project settings in one place. Change decisions here, not inside the code."""
from pathlib import Path

import pandas as pd

# Folders
ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

RANDOM_STATE = 42

# Prediction horizon: spend in the next 90 days after a cut-off date.
HORIZON_DAYS = 90

# Retention budget: the shop contacts the top 10% of customers ranked by a model.
# Also the business measure: share of next-90-day spend captured by that top 10%.
BUDGET_SHARE = 0.10

# Features look back at most this many days before the cut-off, so a feature means the
# same at every cut-off (the first cut-off, 12 Jun 2010, only has ~193 days of history).
FEATURE_DAYS = 180

# Cut-off dates (02_features_and_splits.ipynb). Each target window is
# [cut-off, cut-off + 90 days) and ends on or before the next stage's cut-off.
# Training rows from all four cut-offs are stacked; Sep 2010 adds last year's peak season.
TRAIN_CUTOFFS = [pd.Timestamp(d) for d in ["2010-06-12", "2010-09-12", "2010-12-12", "2011-03-13"]]
VALID_CUTOFF = pd.Timestamp("2011-06-12")
TEST_CUTOFF = pd.Timestamp("2011-09-10")   # latest cut-off with a full window (data ends 9 Dec 2011)
DATA_END = pd.Timestamp("2011-12-09")      # first day not fully in the data
