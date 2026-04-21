# models/regressor.py
# All regression model candidates.

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor


def get_regression_models() -> dict:
    """
    Returns a dictionary of model_name → unfitted model.

    - LinearRegression: simplest possible model — a good baseline.
    - Ridge: linear regression with L2 regularisation (penalises large coefficients).
    - Lasso: linear regression with L1 regularisation (can zero out useless features).
    - DecisionTree: captures non-linear patterns, interpretable.
    - RandomForest: usually the best out-of-the-box performer.
    - GradientBoosting: strongest but slowest.
    """
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1, max_iter=10000),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=10,
            random_state=42,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42,
        ),
    }


def get_regression_hyperparams() -> dict:
    """Hyperparameter grids for RandomizedSearchCV."""
    return {
        "LinearRegression": {},     # no hyperparameters to tune
        "Ridge": {
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        "Lasso": {
            "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        },
        "DecisionTree": {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
        },
        "RandomForest": {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
        },
        "GradientBoosting": {
            "model__n_estimators": [50, 100, 200],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__max_depth": [3, 4, 5],
        },
    }
