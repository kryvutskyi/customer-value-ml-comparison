"""Tests for the measures and the linear-model pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import regression_scores, top_share_captured
from src.models import RULES, predict_spend


def test_top_share_picks_highest_predictions():
    y_true = [100, 0, 0, 0, 0, 0, 0, 0, 0, 0]      # one customer brings all spend
    assert top_share_captured(y_true, [9, 1, 1, 1, 1, 1, 1, 1, 1, 1]) == 1.0   # ranked first -> all captured
    assert top_share_captured(y_true, [1, 9, 1, 1, 1, 1, 1, 1, 1, 1]) == 0.0   # ranked wrong -> nothing


def test_top_share_rounds_up_and_ignores_constant_predictions():
    assert top_share_captured([10, 20, 30], [3, 2, 1]) == 10 / 60    # 10% of 3 rounds up to 1 customer
    assert np.isnan(top_share_captured([10, 20, 30], [5, 5, 5]))


def test_regression_scores():
    s = regression_scores([0, 10], [2, 6])
    assert s["MAE"] == 3
    assert s["RMSE"] == pytest.approx(np.sqrt((4 + 16) / 2))


def test_rules_are_clipped_at_zero():
    X = pd.DataFrame({"spend_last_90d": [-5, 40], "spend_last_180d": [-10, 100]})
    assert RULES["Last 90 days"](X).tolist() == [0, 40]
    assert RULES["MA90"](X).tolist() == [0, 50]


def test_predict_spend_never_below_zero():
    class Fixed:
        def predict(self, X):
            return np.array([-20.0, 0.0, 35.0])
    assert predict_spend(Fixed(), None).tolist() == [0, 0, 35]


def test_tune_on_validation_picks_lowest_mae():
    from sklearn.linear_model import Ridge
    from src.models import tune_on_validation
    X = pd.DataFrame({"x": np.arange(20.0)})
    y = X["x"] * 3
    results, best = tune_on_validation(Ridge(), {"alpha": [1000.0, 0.001]}, X, y, X, y)
    assert len(results) == 2
    assert best.alpha == 0.001                       # tiny penalty fits the straight line best
    assert results["MAE"].idxmin() == 1


def test_tree_models_fit_and_predict_in_pounds():
    from sklearn.base import clone
    from src.models import tree_models
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (200, 3)), columns=["a", "b", "c"])
    y = X["a"] * 2
    for name, (model, grid) in tree_models().items():
        first = {k: v[0] for k, v in grid.items()}          # cheapest setting is enough for a smoke test
        pred = predict_spend(clone(model).set_params(**first).fit(X, y), X)
        assert len(pred) == 200 and (pred >= 0).all(), name


def test_linear_models_use_only_linear_features():
    from src.features import FEATURES, LINEAR_FEATURES
    from src.models import linear_models
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (60, len(FEATURES))), columns=FEATURES)
    y = X["spend_last_180d"]
    model, _ = linear_models()["Linear"]
    fitted = model.fit(X, y)
    assert len(fitted[-1].coef_) == len(LINEAR_FEATURES) == len(FEATURES) - 2
    assert "spend_last_90d" not in LINEAR_FEATURES


# ---------- classification

def test_classification_scores():
    from src.evaluate import classification_scores
    perfect = classification_scores([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["ROC_AUC"] == 1 and perfect["PR_AUC"] == 1
    assert perfect["Brier"] == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)
    rule = classification_scores([0, 1], [-100, -5])           # a rule score, not a probability
    assert rule["ROC_AUC"] == 1 and np.isnan(rule["Brier"])


def test_recency_rule_ranks_recent_buyers_first():
    from src.models import CLASS_RULES
    X = pd.DataFrame({"recency_days": [5, 120, 30]})
    assert CLASS_RULES["Recency"](X).rank(ascending=False).tolist() == [1, 3, 2]


def test_tune_on_validation_maximises_roc_auc():
    from sklearn.tree import DecisionTreeClassifier
    from src.models import tune_on_validation
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 300)})
    y = (X["x"] > 0.5).astype(int)
    results, best = tune_on_validation(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 3]},
                                       X, y, X, y, metric="ROC_AUC")
    assert results["ROC_AUC"].max() == 1.0
    assert results.loc[results["ROC_AUC"].idxmax(), "max_depth"] == best.max_depth


def test_classifiers_fit_and_return_probabilities():
    from sklearn.base import clone
    from src.features import FEATURES
    from src.models import classifier_models, predict_buy
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (200, len(FEATURES))), columns=FEATURES)
    y = (X["spend_last_180d"] > 50).astype(int)
    for name, (model, grid) in classifier_models().items():
        first = {k: v[0] for k, v in grid.items()}
        p = predict_buy(clone(model).set_params(**first).fit(X, y), X)
        assert ((p >= 0) & (p <= 1)).all(), name


def test_svms_return_calibrated_probabilities():
    from sklearn.base import clone
    from src.features import FEATURES
    from src.models import predict_buy, svm_models
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (200, len(FEATURES))), columns=FEATURES)
    y = (X["spend_last_180d"] > 50).astype(int)
    for name, (model, grid) in svm_models().items():
        first = {k: v[0] for k, v in grid.items()}
        p = predict_buy(clone(model).set_params(**first).fit(X, y), X)
        assert ((p > 0) & (p < 1)).all(), name                # sigmoid calibration: never exactly 0 or 1
        assert np.corrcoef(p, X["spend_last_180d"])[0, 1] > 0.5, name


def test_paired_bootstrap_detects_real_and_no_difference():
    from src.evaluate import paired_bootstrap
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    good = y + rng.normal(0, 0.5, 500)           # informative score
    noise = rng.normal(0, 1, 500)                # useless score
    assert paired_bootstrap(y, good, noise, n=200)["significant"]
    same = paired_bootstrap(y, good, good, n=200)
    assert same["difference"] == 0 and not same["significant"]


def test_budget_cutoff():
    from src.evaluate import budget_cutoff
    y = [1, 1, 0, 1, 0, 0, 0, 0, 0, 1]
    p = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    r = budget_cutoff(y, p, share=0.3)             # contact the top 3
    assert r["contacted"] == 3 and r["cutoff_P"] == 0.7
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 4)


def test_two_step_is_probability_times_amount():
    from src.models import predict_two_step
    class Clf:
        def predict_proba(self, X):
            return np.array([[0.8, 0.2], [0.5, 0.5], [0.1, 0.9]])
    class Amount:
        def predict(self, X):
            return np.array([100.0, -50.0, 1000.0])     # negative amount is clipped to £0
    assert predict_two_step(Clf(), Amount(), None).tolist() == pytest.approx([20, 0, 900])
