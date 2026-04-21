# evaluation/metrics.py
# Stage 6: Compute all metrics and print a full report.
#
# WHY DIFFERENT METRICS FOR EACH TASK?
#
# Classification:
#   - Accuracy: simple % correct — misleading on imbalanced data
#   - F1 Score: harmonic mean of precision & recall — better for imbalanced
#   - ROC-AUC: how well the model separates classes — threshold-independent
#   - Confusion Matrix: shows exactly which classes get confused
#
# Regression:
#   - MAE  (Mean Absolute Error): average error in original units — easy to interpret
#   - RMSE (Root Mean Squared Error): penalises large errors more heavily than MAE
#   - R²   (R-squared): proportion of variance explained — 1.0 is perfect, 0 = baseline

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without a display

from sklearn.metrics import (
    # Classification
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    # Regression
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from utils.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """
    Takes a fitted pipeline, test data, and the task type.
    Computes all relevant metrics and optionally saves plots.
    """

    def __init__(
        self,
        pipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        task_type: str,
        model_name: str,
        label_encoder=None,           # only for classification with string labels
        output_dir: str = "outputs",
    ):
        self.pipeline = pipeline
        self.X_test = X_test
        self.y_test = y_test
        self.task_type = task_type
        self.model_name = model_name
        self.label_encoder = label_encoder
        self.output_dir = output_dir

        self.y_pred = None
        self.metrics = {}

    def evaluate(self) -> dict:
        """Run evaluation. Returns a dict of all metrics."""
        import os
        os.makedirs(self.output_dir, exist_ok=True)

        self.y_pred = self.pipeline.predict(self.X_test)

        if self.task_type == "classification":
            self._evaluate_classification()
        else:
            self._evaluate_regression()

        self._plot_feature_importance()
        self._print_summary()
        return self.metrics

    # ── Classification evaluation ──────────────────────────────────────

    def _evaluate_classification(self):
        y_true = self.y_test
        y_pred = self.y_pred

        self.metrics["accuracy"] = accuracy_score(y_true, y_pred)
        self.metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted")

        # ROC-AUC: needs probability scores, not hard predictions
        try:
            y_proba = self.pipeline.predict_proba(self.X_test)
            n_classes = y_proba.shape[1]
            if n_classes == 2:
                self.metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                self.metrics["roc_auc"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="weighted"
                )
        except Exception:
            self.metrics["roc_auc"] = None   # some models don't support predict_proba

        self.metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        self.metrics["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True
        )

        # Plot confusion matrix
        self._plot_confusion_matrix(confusion_matrix(y_true, y_pred))

    # ── Regression evaluation ──────────────────────────────────────────

    def _evaluate_regression(self):
        y_true = self.y_test
        y_pred = self.y_pred

        self.metrics["mae"]  = mean_absolute_error(y_true, y_pred)
        self.metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        self.metrics["r2"]   = r2_score(y_true, y_pred)

        # MAPE: how large is the error as a percentage of the true value
        # Guard against division by zero
        nonzero = y_true != 0
        if nonzero.any():
            self.metrics["mape"] = (
                np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]).mean() * 100
            )
        else:
            self.metrics["mape"] = None

        # Plot predicted vs actual
        self._plot_predictions_vs_actual(y_true, y_pred)

    # ── Plots ──────────────────────────────────────────────────────────

    def _plot_confusion_matrix(self, cm: np.ndarray):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"Confusion Matrix — {self.model_name}")

        # Add numbers inside each cell
        thresh = cm.max() / 2
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        plt.tight_layout()
        path = f"{self.output_dir}/confusion_matrix.png"
        plt.savefig(path, dpi=120)
        plt.close()
        logger.info(f"Confusion matrix saved to {path}")

    def _plot_predictions_vs_actual(self, y_true, y_pred):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Scatter: predicted vs actual — perfect model = diagonal line
        axes[0].scatter(y_true, y_pred, alpha=0.4, s=20, color="steelblue")
        mn = min(y_true.min(), y_pred.min())
        mx = max(y_true.max(), y_pred.max())
        axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect fit")
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")
        axes[0].set_title("Predicted vs Actual")
        axes[0].legend()

        # Residuals histogram — should be centred near 0
        residuals = y_true - y_pred
        axes[1].hist(residuals, bins=30, color="steelblue", edgecolor="white")
        axes[1].axvline(0, color="red", linestyle="--")
        axes[1].set_xlabel("Residual (actual − predicted)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Residuals distribution")

        plt.suptitle(f"{self.model_name}", fontsize=13)
        plt.tight_layout()
        path = f"{self.output_dir}/predictions_vs_actual.png"
        plt.savefig(path, dpi=120)
        plt.close()
        logger.info(f"Predictions plot saved to {path}")

    def _plot_feature_importance(self):
        """
        Extract feature importances if the model supports it.
        Works for RandomForest, GradientBoosting, DecisionTree.
        """
        try:
            model = self.pipeline.named_steps["model"]
            if not hasattr(model, "feature_importances_"):
                return

            importances = model.feature_importances_
            preprocessor = self.pipeline.named_steps["preprocessor"]
            feature_names = preprocessor.get_feature_names_out()

            fi_df = pd.DataFrame({
                "feature": feature_names,
                "importance": importances,
            }).sort_values("importance", ascending=True).tail(20)  # top 20

            fig, ax = plt.subplots(figsize=(8, max(4, len(fi_df) * 0.35)))
            ax.barh(fi_df["feature"], fi_df["importance"], color="steelblue")
            ax.set_xlabel("Importance")
            ax.set_title(f"Feature Importances — {self.model_name}")
            plt.tight_layout()
            path = f"{self.output_dir}/feature_importance.png"
            plt.savefig(path, dpi=120)
            plt.close()
            logger.info(f"Feature importance plot saved to {path}")

        except Exception as e:
            logger.warning(f"Could not extract feature importances: {e}")

    # ── Summary printout ───────────────────────────────────────────────

    def _print_summary(self):
        logger.info("=" * 55)
        logger.info(f"  EVALUATION REPORT — {self.model_name}")
        logger.info("=" * 55)

        if self.task_type == "classification":
            logger.info(f"  Accuracy   : {self.metrics['accuracy']:.4f}")
            logger.info(f"  F1 (weighted): {self.metrics['f1_weighted']:.4f}")
            if self.metrics["roc_auc"] is not None:
                logger.info(f"  ROC-AUC    : {self.metrics['roc_auc']:.4f}")
        else:
            logger.info(f"  MAE        : {self.metrics['mae']:.4f}")
            logger.info(f"  RMSE       : {self.metrics['rmse']:.4f}")
            logger.info(f"  R²         : {self.metrics['r2']:.4f}")
            if self.metrics.get("mape") is not None:
                logger.info(f"  MAPE       : {self.metrics['mape']:.2f}%")

        logger.info("=" * 55)
