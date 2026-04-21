# models/classifier.py
# All classification model candidates.
# Each function returns an (unfitted) sklearn-compatible estimator.

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


def get_classification_models() -> dict:
    """
    Returns a dictionary of model_name → unfitted model.

    Why these models?
    - LogisticRegression: fast baseline, works great on linearly separable data.
    - DecisionTree: simple, interpretable, catches non-linear patterns.
    - RandomForest: powerful ensemble, robust to overfitting, usually top performer.
    - GradientBoosting: even more powerful, but slower to train.
    - KNeighbors: non-parametric, simple logic (nearest neighbours vote).

    We always start with multiple candidates and let cross-validation
    pick the winner — never assume one model will win.
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,      # increase iterations so it converges on harder datasets
            random_state=42,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,       # limit depth to avoid overfitting
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,   # 100 trees — good balance of speed vs accuracy
            random_state=42,
            n_jobs=-1,          # use all CPU cores
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=42,
        ),
        "KNeighbors": KNeighborsClassifier(
            n_neighbors=5,
        ),
    }


def get_classification_hyperparams() -> dict:
    """
    Hyperparameter grids for RandomizedSearchCV.
    Only the top 2-3 models (by cross-val score) get tuned.
    """
    return {
        "LogisticRegression": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["lbfgs", "saga"],
        },
        "DecisionTree": {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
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
        "KNeighbors": {
            "model__n_neighbors": [3, 5, 7, 11, 15],
            "model__weights": ["uniform", "distance"],
        },
    }
