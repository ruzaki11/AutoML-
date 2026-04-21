# api.py — FastAPI web interface for the AutoML pipeline
#
# INSTALL:
#   pip install fastapi uvicorn python-multipart
#
# RUN:
#   cd automl/
#   uvicorn api:app --reload --port 8000
#
# Then open: http://localhost:8000/docs  ← interactive API docs (no UI needed)

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from main import run_pipeline
from ingestion.loader import EXTENSION_MAP
from utils.logger import get_logger

logger = get_logger("automl.api")

app = FastAPI(
    title="AutoML API",
    description="Upload any data file — get back a trained model and evaluation metrics.",
    version="1.0.0",
)

# Allow requests from any frontend origin
# (needed when you later build a separate React / HTML frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_EXTENSIONS = sorted(EXTENSION_MAP.keys())


# ── POST /predict ──────────────────────────────────────────────────────
@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Data file to analyse"),
    target: str = Form(default="", description="Target column (leave empty = last column)"),
    task: str = Form(default="", description="'classification' or 'regression' (leave empty = auto-detect)"),
):
    """
    Run the full AutoML pipeline on an uploaded file.

    Returns the detected task type, best model name, all evaluation
    metrics, and cross-validation scores for every candidate model.
    """
    # Validate extension
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in EXTENSION_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Read file into memory — no writing to disk
    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    logger.info(f"Received: {file.filename} ({len(file_bytes)/1024:.1f} KB)")

    # Clean optional fields
    target_col = target.strip() or None
    task_type  = task.strip()   or None

    if task_type and task_type not in ("classification", "regression"):
        raise HTTPException(
            status_code=400,
            detail="task must be 'classification' or 'regression'."
        )

    # Run pipeline
    start = time.time()
    try:
        result = run_pipeline(
            file_bytes=file_bytes,
            filename=file.filename,
            target_col=target_col,
            task_type=task_type,
        )
    except ValueError as e:
        # Expected errors: wrong column name, ID column, etc.
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        # Unexpected errors: log full traceback, return clean message
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    elapsed = round(time.time() - start, 2)

    return JSONResponse(content={
        "status":     "success",
        "time_taken": f"{elapsed}s",
        "file":       file.filename,
        "task_type":  result["task_type"],
        "target_col": result["target_col"],
        "best_model": result["best_model"],
        "metrics":    _serialise_metrics(result["metrics"]),
        "cv_results": {k: round(v, 4) for k, v in result["cv_results"].items()},
    })


# ── GET /outputs/{filename} ────────────────────────────────────────────
@app.get("/outputs/{filename}")
def get_plot(filename: str):
    """Download a generated plot (confusion matrix, feature importance, etc.)"""
    path = os.path.join("outputs", filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"'{filename}' not found in outputs/.")
    return FileResponse(path)


# ── GET /health ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Health check — useful for deployment monitoring and load balancers."""
    return {"status": "ok"}


# ── Helper ─────────────────────────────────────────────────────────────
def _serialise_metrics(metrics: dict) -> dict:
    """
    Make the metrics dict safe to serialise as JSON.

    The confusion matrix and classification report are excluded here —
    they are large nested structures. A dedicated endpoint can expose
    them if needed in the future.
    """
    EXCLUDE = {"confusion_matrix", "classification_report"}
    clean = {}
    for k, v in metrics.items():
        if k in EXCLUDE:
            continue
        if isinstance(v, float):
            clean[k] = round(v, 4)
        else:
            clean[k] = v
    return clean
