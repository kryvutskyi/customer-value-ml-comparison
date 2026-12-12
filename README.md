# Customer value ML comparison

**Question:** with a limited retention budget (the top 10% of existing customers), which customers should an online shop prioritise, based on their expected spend in the next 90 days?

**Answer:** a simple rule wins. Ranking customers by **MA90** (spend in the last 180 days ÷ 2) captured **58.4%** of next-quarter spend in the top 10% on an untouched test period, and none of 8 models (linear, Ridge, Lasso, decision tree, random forest, XGBoost and two two-step versions) beat it significantly. To find customers who will **come back at all**, **logistic regression** beats a rule: 91% of its top 10% bought, against 78% when ranking by days since last order.

![Cumulative gains on the test period](reports/figures/test_gains.png)

## Results (test period: 10 Sep – 8 Dec 2011, 5,256 customers)

<!-- results:start -->
| Spend ranking | Top 10% captures | MAE |
| --- | --- | --- |
| **MA90 rule** | **58.4%** | **£377** |
| Lasso | 58.4% | £389 |
| Random forest | 58.3% | £401 |
| Two-step (XGBoost × forest) | 58.3% | £404 |
| XGBoost | 57.2% | £406 |
| Last 90 days rule | 56.2% | £407 |

| Who buys | ROC AUC | Precision in top 10% |
| --- | --- | --- |
| Recency rule | 0.737 | 77.8% |
| **Logistic regression** | **0.755** | **91.4%** |
| XGBoost | 0.761 | 91.6% |
<!-- results:end -->

Tables are built from `reports/results/` by `python scripts/update_readme_tables.py`.

- **Pre-registered:** the recommendation and what would count as success were written down (3 Dec 2026, top of notebook 05) before the test period was opened. Both checks passed (paired bootstrap, 95%). The git history starts later than that, so the date is my own record, not something git can prove.
- **Why a rule wins:** the models rely on the same 3–4 activity features (recency, orders, spend) that the rule already summarises. About 65% at validation and 58% at test looks like the ceiling of these 180-day activity features with the models tried (squared-error loss); longer customer history and other loss functions were not tested.
- **Spend is concentrated:** 5% of customers bring 49% of next-quarter spend. Inactive customers (47%) all look the same to every model with these 180-day features, yet bring 10.5% of spend in the autumn peak, so they suit a separate win-back mailing.

![Customer groups](reports/figures/customer_groups.png)

**Limitations:** one test period (one autumn peak); the models find who will buy, not who can be persuaded (that needs an A/B test or uplift model); transaction history only; one UK gift retailer with many wholesalers.

Full story: [`notebooks/report.ipynb`](notebooks/report.ipynb).

## Method

- **Data:** UCI Online Retail II (CC BY 4.0), a UK online gift retailer, 1 Dec 2009 – 9 Dec 2011, ~1.07M transactions.
- **Rows:** one per customer per cut-off date. Features use only the 180 days before the cut-off; targets are net spend and "bought or not" in the 90 days after.
- **Time-based splits:** training cut-offs Jun 2010 – Mar 2011, validation Jun 2011, test Sep 2011 (used once). Every target window ends before the next stage's cut-off, so no future data leaks in. Preprocessing sits inside scikit-learn pipelines.
- **Models:** spend: mean/median, last-90-days and MA90 rules, linear, Ridge, Lasso, decision tree, random forest, XGBoost, two-step P(buy) × spend-if-buying. Buy: base rate, recency rule, logistic regression, linear and RBF SVM (calibrated), decision tree, random forest, XGBoost. All tuned the same way on validation.
- **Measures:** MAE, RMSE, share of spend captured by the top 10%; ROC AUC, PR AUC, Brier, precision at the budget; error by customer group; permutation importance.

## How to run

Tested with Python 3.15.2; `requirements.txt` pins the exact package versions used for these results.

1. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. Download `online_retail_II.xlsx` from https://archive.ics.uci.edu/dataset/502/online+retail+ii into `data/raw/`.
3. Run the notebooks in order (01 → 05, then `report.ipynb`). 05 takes ~5 minutes and saves the results the report reads.
4. Tests: `pytest`
5. After re-running 05: `python scripts/update_readme_tables.py` refreshes the tables above.

## Project structure

| File | Contents |
| --- | --- |
| `data/raw/` | Original Excel file, never edited (not on GitHub) |
| `data/processed/` | Cleaned transactions and customer tables made by code (not on GitHub) |
| `notebooks/01_data_checks.ipynb` | First look at the data: missing IDs, cancellations, odd codes, prices, wholesalers |
| `notebooks/02_features_and_splits.ipynb` | Choosing cut-off dates, the 90-day target and customer features |
| `notebooks/03_regression.ipynb` | Spend models: benchmarks, linear, Ridge, Lasso, tree, random forest, XGBoost |
| `notebooks/04_classification.ipynb` | Buy-again models: simple rule, logistic, SVM, tree, forest, XGBoost; cut-off choice; two-step method |
| `notebooks/05_test_evaluation.ipynb` | Pre-registered, one-time evaluation on the untouched test period; error analysis and model explanation |
| `notebooks/report.ipynb` | Final story: question, data, results table, key charts, business conclusion, limitations |
| `src/config.py` | All settings in one place: file paths, cut-off dates, 90-day horizon, random seed |
| `src/data.py` | Load the Excel file and clean it |
| `src/features.py` | Build customer features and targets at a cut-off date; create train/validation/test splits |
| `src/models.py` | Model definitions and the settings to tune |
| `src/evaluate.py` | Measures: MAE, RMSE, ROC AUC, precision/recall, top-10% spend captured, paired bootstrap |
| `scripts/update_readme_tables.py` | Rebuilds the README results tables from `reports/results/` |
| `tests/` | Checks for cleaning, no future data in features, correct splits and measures |
| `reports/results/` | Test-period result tables saved by notebook 05 and read by the report |
| `reports/figures/` | Saved charts for the README and LinkedIn |
| `requirements.txt` | Python packages and versions |

## Data, licence and AI use

- **Data:** Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/502/online+retail+ii, licensed CC BY 4.0. Not included in this repo; download it as described above.
- **Code:** MIT licence (see `LICENSE`).
- **AI use:** I used Claude as a coding assistant for drafting code, debugging and suggesting tests. The decisions on targets, time splits, cleaning, model choice and interpretation are mine.
