# models/trainer.py
# Stage 4 + 5: Train candidates with cross-validation, then tune the best ones.
#
# KEY CONCEPTS:
#
# Cross-validation (CV):
#   Split data into k folds. Train on k-1 folds, validate on the remaining fold.
#   Repeat k times. Average the scores. This gives a much more reliable
#   performance estimate than a single train/test split.
#
# RandomizedSearchCV:
#   Instead of trying every combination (grid search), randomly sample
#   n_iter combinations. Much faster, nearly as good.

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV,
    StratifiedKFold,
    KFold,
)

from models.classifier import get_classification_models, get_classification_hyperparams
from models.regressor import get_regression_models, get_regression_hyperparams
from utils.logger import get_logger

logger = get_logger(__name__)

# How many of the top models get sent to hyperparameter tuning
TOP_N_FOR_HPO = 2


class ModelTrainer:
    """
    Orchestrates:
    1. Train/test split
    2. Cross-validation on all candidates
    3. Hyperparameter tuning on the top N candidates
    4. Final evaluation on the held-out test set
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        preprocessor,
        task_type: str,
        test_size: float = 0.2,
        cv_folds: int = 5,
        random_state: int = 42,
    ):
        self.X = X
        self.y = y
        self.preprocessor = preprocessor
        self.task_type = task_type
        self.test_size = test_size
        self.cv_folds = cv_folds
        self.random_state = random_state

        # Results will be populated during train()
        self.cv_results = {}          # name → mean CV score
        self.best_model_name = None
        self.best_pipeline = None     # full Pipeline (preprocessor + model)
        self.X_train = self.X_test = self.y_train = self.y_test = None

    def train(self):
        """Main method. Returns the best fitted pipeline."""
        self._split_data()
        self._run_cross_validation()
        self._tune_best_models()
        return self.best_pipeline, self.X_test, self.y_test

    # ── Step 1: Split ──────────────────────────────────────────────────

    def _split_data(self):
        """
        Hold out 20% of data as the final test set.
        This data is NEVER seen during training or cross-validation.
        It's only used at the very end to report honest performance.
        
        stratify=y for classification ensures class proportions are preserved
        in both train and test sets — important for imbalanced datasets.
        """
        stratify = self.y if self.task_type == "classification" else None

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        logger.info(
            f"Train: {len(self.X_train)} samples | Test: {len(self.X_test)} samples"
        )

    # ── Step 2: Cross-validation on all candidates ─────────────────────

    def _run_cross_validation(self):
        """
        Run k-fold cross-validation on every model candidate.
        Build a full Pipeline (preprocessor + model) for each candidate
        so preprocessing is properly done inside the fold.
        """
        logger.info(f"Running {self.cv_folds}-fold cross-validation on all candidates...")

        # Get the right set of candidate models
        if self.task_type == "classification":
            models = get_classification_models()
            scoring = "f1_weighted"       # F1 handles imbalanced classes well
            cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        else:
            models = get_regression_models()
            scoring = "neg_root_mean_squared_error"   # negative because sklearn maximises
            cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)

        for name, model in models.items():
            # Wrap preprocessor + model in a Pipeline
            # This ensures the preprocessor fits on training folds only
            full_pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model),
            ])

            scores = cross_val_score(
                full_pipeline,
                self.X_train,
                self.y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
            )

            mean_score = scores.mean()
            std_score  = scores.std()

            # For regression, convert from negative back to positive
            if self.task_type == "regression":
                mean_score = abs(mean_score)

            self.cv_results[name] = mean_score
            logger.info(
                f"  {name:25s}  CV score = {mean_score:.4f} ± {std_score:.4f}"
            )

        # Sort results — for regression lower RMSE is better, so reverse accordingly
        reverse = (self.task_type == "classification")   # higher F1 is better
        self.cv_results = dict(
            sorted(self.cv_results.items(), key=lambda x: x[1], reverse=reverse)
        )

        self.best_model_name = list(self.cv_results.keys())[0]
        logger.info(f"Top candidate after CV: {self.best_model_name}")

    # ── Step 3: Hyperparameter tuning on top N ─────────────────────────

    def _tune_best_models(self):
        """
        Take the top N models from cross-validation and tune their hyperparameters.
        Then pick the overall winner and fit it on the full training set.
        """
        logger.info(f"Tuning top {TOP_N_FOR_HPO} models...")

        if self.task_type == "classification":
            all_models   = get_classification_models()
            all_hparams  = get_classification_hyperparams()
            scoring      = "f1_weighted"
            cv           = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        else:
            all_models   = get_regression_models()
            all_hparams  = get_regression_hyperparams()
            scoring      = "neg_root_mean_squared_error"
            cv           = KFold(n_splits=3, shuffle=True, random_state=self.random_state)

        top_names = list(self.cv_results.keys())[:TOP_N_FOR_HPO]
        tuned_results = {}

        for name in top_names:
            model     = all_models[name]
            hparams   = all_hparams.get(name, {})

            full_pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model),
            ])

            # If no hyperparams defined, just fit as-is
            if not hparams:
                logger.info(f"  {name}: no hyperparameters to tune — fitting directly.")
                full_pipeline.fit(self.X_train, self.y_train)
                tuned_results[name] = full_pipeline
                continue

            search = RandomizedSearchCV(
                full_pipeline,
                param_distributions=hparams,
                n_iter=20,              # try 20 random combinations
                scoring=scoring,
                cv=cv,
                n_jobs=-1,
                random_state=self.random_state,
                verbose=0,
            )
            search.fit(self.X_train, self.y_train)

            best_score = abs(search.best_score_)
            logger.info(f"  {name}: best tuned score = {best_score:.4f} | params = {search.best_params_}")
            tuned_results[name] = search.best_estimator_

        # Pick winner: for classification take first (highest F1),
        # for regression compare tuned RMSE on validation (just use first for now)
        self.best_model_name = top_names[0]
        self.best_pipeline   = tuned_results[top_names[0]]

        logger.info(f"Best model selected: {self.best_model_name}")
