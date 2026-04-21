# main.py — AutoML pipeline entry point
#
# HOW TO RUN:
#   python main.py --file data.csv
#   python main.py --file data.xlsx --target price
#   python main.py --file data.json --target label --task classification
#   python main.py --file data.sqlite --target churn

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from ingestion.loader import DataLoader, EXTENSION_MAP
from detection.problem_detector import ProblemDetector
from preprocessing.pipeline_builder import PreprocessingPipelineBuilder
from models.trainer import ModelTrainer
from evaluation.metrics import Evaluator
from utils.logger import get_logger
logger = get_logger("automl.main")

SUPPORTED_EXTENSIONS = sorted(EXTENSION_MAP.keys())


def run_pipeline(
    filepath: str = None,
    file_bytes: bytes = None,
    filename: str = None,
    target_col: str = None,
    task_type: str = None,
):
    """
    Full AutoML pipeline from any supported file to evaluation report.

    Parameters
    ----------
    filepath   : path to file on disk (use this OR file_bytes)
    file_bytes : raw file bytes (for API uploads)
    filename   : original filename — used to detect format (required with file_bytes)
    target_col : column to predict (default: last column)
    task_type  : override detection — 'classification' or 'regression'
    """
    logger.info("=" * 55)
    logger.info("  AutoML Pipeline Starting")
    logger.info("=" * 55)

    # ── Stage 1: Load ──────────────────────────────────────────────────
    logger.info("\n[Stage 1] Loading data...")
    loader = DataLoader(filepath=filepath, file_bytes=file_bytes, filename=filename)
    df = loader.load()

    # Detect target column if not provided
    if target_col is None:
        target_col = df.columns[-1]

    # ── Stage 2: Detect task ───────────────────────────────────────────
    logger.info("\n[Stage 2] Detecting problem type...")
    detector = ProblemDetector(df, target_col)
    report = detector.detect()

    if task_type:
        if task_type not in ("classification", "regression"):
            raise ValueError("task_type must be 'classification' or 'regression'")
        logger.info(f"Manual override: task_type='{task_type}'")
        report["task_type"] = task_type

    detected_task   = report["task_type"]
    detected_target = report["target_col"]

    logger.info(f"Task: {detected_task.upper()} | Target: '{detected_target}'")
    for w in report["warnings"]:
        logger.warning(f"  {w}")

    # Drop rows where target is missing
    df = df.dropna(subset=[detected_target]).reset_index(drop=True)

    # ── Stage 3: Preprocessing ─────────────────────────────────────────
    logger.info("\n[Stage 3] Building preprocessing pipeline...")
    builder = PreprocessingPipelineBuilder(df, detected_target, detected_task)
    X, y, preprocessor = builder.build()
    y, label_encoder = builder.encode_target()

    # ── Stage 4 + 5: Training + HPO ────────────────────────────────────
    logger.info("\n[Stage 4] Training & selecting best model...")
    trainer = ModelTrainer(X=X, y=y, preprocessor=preprocessor, task_type=detected_task)
    best_pipeline, X_test, y_test = trainer.train()

    # ── Stage 6: Evaluation ────────────────────────────────────────────
    logger.info("\n[Stage 6] Evaluating best model on held-out test set...")
    evaluator = Evaluator(
        pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        task_type=detected_task,
        model_name=trainer.best_model_name,
        label_encoder=label_encoder,
        output_dir="outputs",
    )
    metrics = evaluator.evaluate()

    logger.info(f"\nDone. Plots saved to outputs/")
    return {
        "task_type":  detected_task,
        "target_col": detected_target,
        "best_model": trainer.best_model_name,
        "cv_results": trainer.cv_results,
        "metrics":    metrics,
        "pipeline":   best_pipeline,
    }


# ── CLI ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AutoML — supports CSV, Excel, JSON, JSONL, Parquet, SQLite, TSV, HTML"
    )
    parser.add_argument(
        "--file", required=True,
        help=f"Path to data file. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    )
    parser.add_argument("--target_col", default=None, help="Target column (default: last column)")
    parser.add_argument("--task",   default=None, help="Override: 'classification' or 'regression'")
    args = parser.parse_args()

    run_pipeline(filepath=args.file, target_col=args.target_col, task_type=args.task)