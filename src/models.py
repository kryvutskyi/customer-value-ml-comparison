"""Model definitions and the settings to tune (regression and classification).

Target is spend in £ (raw scale). A log-scale target was tried in 03_regression.ipynb and
dropped: it under-predicted spend (mean prediction £164 vs actual £330) and ranked customers worse.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .features import LINEAR_FEATURES
from .evaluate import classification_scores, regression_scores

# Rule benchmarks: no fitting, just a column of the features
RULES = {
    "Last 90 days": lambda X: X["spend_last_90d"].clip(lower=0),
    "MA90": lambda X: (X["spend_last_180d"] / 2).clip(lower=0),   # mean of the last two 90-day periods
}


def constant_benchmarks():
    return {"Mean": DummyRegressor(strategy="mean"), "Median": DummyRegressor(strategy="median")}


def linear_models():
    """Model name -> (unfitted pipeline, settings to try on the validation cut-off).

    The pipeline first keeps only LINEAR_FEATURES (drops the collinear 90-day pair), so it
    takes the same X as every other model. The scaler is fitted on training rows only.
    """
    def pipe(model):
        keep = ColumnTransformer([("keep", "passthrough", LINEAR_FEATURES)])
        return make_pipeline(keep, StandardScaler(), model)

    return {
        "Linear": (pipe(LinearRegression()), {}),
        "Ridge": (pipe(Ridge()), {"ridge__alpha": np.logspace(-2, 4, 13)}),
        "Lasso": (pipe(Lasso(random_state=config.RANDOM_STATE, max_iter=10_000)), {"lasso__alpha": np.logspace(-2, 2, 9)}),
    }


def tree_models():
    """Model name -> (unfitted model, settings to try on the validation cut-off).

    Trees split on thresholds, so no scaling is needed. All use squared error, like the
    linear models, so differences come from the model type, not the loss. Grids are larger
    than for Ridge/Lasso because trees have 3-4 settings that interact instead of one.
    """
    seed = config.RANDOM_STATE
    return {
        "Decision tree": (DecisionTreeRegressor(random_state=seed), {
            "max_depth": [3, 4, 5, 6, 8, 10, None],
            "min_samples_leaf": [5, 10, 20, 50, 100, 200],
        }),
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1), {
            "max_depth": [5, 8, 12, None],
            "min_samples_leaf": [1, 5, 20, 50],
            "max_features": [0.33, 0.66, 1.0],      # share of features each split may look at
        }),
        "XGBoost": (XGBRegressor(n_estimators=300, random_state=seed, n_jobs=-1), {
            "max_depth": [3, 4, 6, 8],
            "learning_rate": [0.03, 0.1],
            "min_child_weight": [1, 10, 50],
            "subsample": [0.8, 1.0],                # share of rows each tree sees
        }),
    }


# ---------- classification: will the customer buy in the next 90 days?

# Rule benchmark: most recent buyers first (minus recency, so a higher score = more likely to buy)
CLASS_RULES = {"Recency": lambda X: -X["recency_days"]}


def class_benchmarks():
    """Same P(buy) for everyone = the training share of buyers. Can't rank (ROC AUC 0.5); Brier baseline."""
    return {"Base rate": DummyClassifier(strategy="prior")}


def classifier_models():
    """Model name -> (unfitted model, settings to try). Same shapes as the regression grids.

    Logistic regression uses LINEAR_FEATURES and a scaler (like the linear regressions);
    trees use all features. Tuned on validation ROC AUC.
    """
    seed = config.RANDOM_STATE
    keep = ColumnTransformer([("keep", "passthrough", LINEAR_FEATURES)])
    return {
        "Logistic": (make_pipeline(keep, StandardScaler(), LogisticRegression(max_iter=1000)), {
            "logisticregression__C": np.logspace(-3, 2, 11),     # C = 1 / penalty strength
        }),
        "Decision tree": (DecisionTreeClassifier(random_state=seed), {
            "max_depth": [3, 4, 5, 6, 8, 10, None],
            "min_samples_leaf": [5, 10, 20, 50, 100, 200],
        }),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1), {
            "max_depth": [5, 8, 12, None],
            "min_samples_leaf": [1, 5, 20, 50],
            "max_features": [0.33, 0.66, 1.0],
        }),
        "XGBoost": (XGBClassifier(n_estimators=300, random_state=seed, n_jobs=-1), {
            "max_depth": [3, 4, 6, 8],
            "learning_rate": [0.03, 0.1],
            "min_child_weight": [1, 10, 50],
            "subsample": [0.8, 1.0],
        }),
    }


def svm_models():
    """SVMs: model name -> (unfitted model, settings to try).

    SVMs give a distance from the dividing line, not a probability, so each is wrapped in
    sigmoid (Platt) calibration learned with 5-fold cross-validation inside the training rows.
    Both use LINEAR_FEATURES, scaled: SVMs work with distances, so a repeated feature would count twice.
    """
    keep = ColumnTransformer([("keep", "passthrough", LINEAR_FEATURES)])

    def calibrated(svm):
        return CalibratedClassifierCV(make_pipeline(keep, StandardScaler(), svm), method="sigmoid", cv=5)

    return {
        "SVM linear": (calibrated(LinearSVC(max_iter=5000)), {
            "estimator__linearsvc__C": np.logspace(-3, 2, 11),
        }),
        "SVM RBF": (calibrated(SVC()), {
            "estimator__svc__C": [0.1, 1, 10],
            "estimator__svc__gamma": ["scale", 0.01, 0.1, 1],   # how far one customer's influence reaches
        }),
    }


def predict_buy(model, X):
    """P(buy in the next 90 days) from a fitted classifier."""
    return model.predict_proba(X)[:, 1]


def predict_two_step(classifier, amount_model, X):
    """Two-step expected spend = P(buy) x expected spend if buying.

    `amount_model` is trained on buyers only. Exact because "buy" means spend > £0: every
    non-buyer has spend £0, so E[spend] = P(buy) x E[spend | buy].
    """
    return predict_buy(classifier, X) * predict_spend(amount_model, X)


def predict_spend(model, X):
    """Model predictions in £, never below £0 (spend can't be negative; linear models can go below)."""
    return np.clip(model.predict(X), 0, None)


def tune_on_validation(model, grid: dict, X_train, y_train, X_valid, y_valid, metric: str = "MAE"):
    """Fit `model` once per combination in `grid`, score on the validation cut-off.

    Returns (table of scores per setting, the best model, fitted on the training rows).
    Regression metrics (MAE, RMSE): lower is better. Classification metrics (ROC_AUC, PR_AUC):
    higher is better; Brier: lower is better. An empty grid fits the model once as it is.
    """
    classification = metric in ("ROC_AUC", "PR_AUC", "Brier")
    predict, scores = (predict_buy, classification_scores) if classification else (predict_spend, regression_scores)
    rows, fitted = [], []
    for params in ParameterGrid(grid):
        m = clone(model).set_params(**params).fit(X_train, y_train)
        rows.append({**params, **scores(y_valid, predict(m, X_valid))})
        fitted.append(m)
    results = pd.DataFrame(rows)
    best = results[metric].idxmax() if metric in ("ROC_AUC", "PR_AUC") else results[metric].idxmin()
    return results, fitted[best]
