"""Rebuild the two results tables in README.md from reports/results/*.csv.

Run after notebook 05:  python scripts/update_readme_tables.py
Only the text between the <!-- results:start --> and <!-- results:end --> markers is replaced.
Standard library only, so it runs without the project environment.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

# Rows shown in the README, in this order; the recommended model is in bold.
SPEND_ROWS = ["MA90", "Lasso", "Random forest", "Two-step strong (XGBoost × forest)", "XGBoost", "Last 90 days"]
SPEND_LABELS = {"MA90": "MA90 rule", "Two-step strong (XGBoost × forest)": "Two-step (XGBoost × forest)",
                "Last 90 days": "Last 90 days rule"}
SPEND_BEST = "MA90"
BUY_ROWS = ["Recency", "Logistic", "XGBoost"]
BUY_LABELS = {"Recency": "Recency rule", "Logistic": "Logistic regression"}
BUY_BEST = "Logistic"


def read(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return {row[""]: row for row in csv.DictReader(f)}


def row(cells, bold):
    cells = [f"**{c}**" if bold else c for c in cells]
    return "| " + " | ".join(cells) + " |"


def tables():
    spend, buy, budget = read("test_spend.csv"), read("test_buy.csv"), read("test_budget.csv")
    lines = ["| Spend ranking | Top 10% captures | MAE |", "| --- | --- | --- |"]
    for m in SPEND_ROWS:
        r = spend[m]
        lines.append(row([SPEND_LABELS.get(m, m), f"{float(r['top10_captured']):.1%}", f"£{float(r['MAE']):,.0f}"],
                         m == SPEND_BEST))
    lines += ["", "| Who buys | ROC AUC | Precision in top 10% |", "| --- | --- | --- |"]
    for m in BUY_ROWS:
        lines.append(row([BUY_LABELS.get(m, m), f"{float(buy[m]['ROC_AUC']):.3f}",
                          f"{float(budget[m]['precision']):.1%}"], m == BUY_BEST))
    return "\n".join(lines)


def main():
    text = README.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{tables()}\n{END}{tail}"
    if new != text:
        README.write_text(new, encoding="utf-8")
        print("README tables updated.")
    else:
        print("README tables already match reports/results/.")


if __name__ == "__main__":
    main()
