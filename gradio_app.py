# gradio_app.py — Visual UI for the AutoML pipeline
#open: http://127.0.0.1:7860

import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

# We import run_pipeline directly so the Gradio app works
# even without the FastAPI server running
from main import run_pipeline


#  Core function Gradio calls on submit 
def run_automl(file, target_col: str, task_override: str):
    """
    This is the function Gradio wires to the Submit button.

    Gradio passes:
      file        — a tempfile object with a .name attribute (the path)
      target_col  — string from the text input
      task_override — string from the dropdown

    We return multiple values — one per output component.
    """

    # Gradio gives us a temp file path when user uploads
    if file is None:
        return (
            "No file uploaded.",   # summary
            None,                  # metrics table
            None,                  # cv table
            None,                  # confusion matrix image
            None,                  # feature importance image
        )

    filepath   = file.name
    filename   = os.path.basename(filepath)
    target     = target_col.strip() or None
    task       = task_override if task_override != "Auto-detect" else None

    try:
        result = run_pipeline(
            filepath=filepath,
            filename=filename,
            target_col=target,
            task_type=task,
        )
    except Exception as e:
        return str(e), None, None, None, None

    #  Build summary text 
    task_type  = result["task_type"]
    target_col_used = result["target_col"]
    best_model = result["best_model"]
    metrics    = result["metrics"]

    summary = f"""Task detected   : {task_type.upper()}
Target column   : {target_col_used}
Best model      : {best_model}"""

    #  Build metrics table 
    # Gradio's gr.Dataframe expects a list of [label, value] rows
    METRIC_LABELS = {
        "accuracy":    "Accuracy",
        "f1_weighted": "F1 Score (weighted)",
        "roc_auc":     "ROC-AUC",
        "mae":         "MAE",
        "rmse":        "RMSE",
        "r2":          "R²",
        "mape":        "MAPE %",
    }

    metric_rows = []
    for key, label in METRIC_LABELS.items():
        val = metrics.get(key)
        if val is not None:
            metric_rows.append([label, f"{val:.4f}"])

    #  Build CV scores table 
    cv = result["cv_results"]
    best_score = list(cv.values())[0]    # already sorted, first = best
    cv_rows = [
        [
            f"★ {name}" if i == 0 else name,
            f"{score:.4f}",
            f"{score / best_score * 100:.1f}%"
        ]
        for i, (name, score) in enumerate(cv.items())
    ]

    # ── Load plot images 
    # run_pipeline saves plots to outputs/ — Gradio can display them directly
    outputs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

    def load_img(name):
        path = os.path.join(outputs_dir, name)
        return path if os.path.exists(path) else None

    if task_type == "classification":
        plot1 = load_img("confusion_matrix.png")
        plot2 = load_img("feature_importance.png")
    else:
        plot1 = load_img("predictions_vs_actual.png")
        plot2 = load_img("feature_importance.png")

    return summary, metric_rows, cv_rows, plot1, plot2


#  Build the Gradio interface 
# gr.Blocks() lets you control layout manually.
# Think of it like HTML divs — you arrange components in rows and columns.

with gr.Blocks(title="AutoML", theme=gr.themes.Soft()) as demo:

    # Header
    gr.Markdown("# AutoML Pipeline")
    gr.Markdown(
        "Upload any data file — the pipeline detects the task, "
        "trains and compares models, and returns full evaluation metrics."
    )

    #  Input section 
    with gr.Row():

        with gr.Column(scale=2):
            file_input = gr.File(
                label="Upload your data file",
                file_types=[".csv", ".xlsx", ".xls", ".json",
                            ".jsonl", ".tsv", ".txt", ".sqlite", ".db"],
            )

        with gr.Column(scale=1):
            target_input = gr.Textbox(
                label="Target column",
                placeholder="Leave empty = last column",
            )
            task_input = gr.Dropdown(
                label="Task type",
                choices=["Auto-detect", "classification", "regression"],
                value="Auto-detect",
            )
            submit_btn = gr.Button("Run AutoML", variant="primary")

    # Output section 
    with gr.Row():
        summary_out = gr.Textbox(
            label="Summary",
            lines=3,
            interactive=False,
        )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Evaluation metrics")
            metrics_out = gr.Dataframe(
                headers=["Metric", "Score"],
                datatype=["str", "str"],
                interactive=False,
                wrap=True,
            )

        with gr.Column():
            gr.Markdown("### Model comparison (CV scores)")
            cv_out = gr.Dataframe(
                headers=["Model", "CV Score", "Relative"],
                datatype=["str", "str", "str"],
                interactive=False,
                wrap=True,
            )

    with gr.Row():
        plot1_out = gr.Image(label="Confusion matrix / Predictions vs Actual")
        plot2_out = gr.Image(label="Feature importance")

    #  Wire button to function 
    submit_btn.click(
        fn=run_automl,
        inputs=[file_input, target_input, task_input],
        outputs=[summary_out, metrics_out, cv_out, plot1_out, plot2_out],
    )

    gr.Markdown(
        "Supports: CSV · Excel · JSON · JSONL · TSV · SQLite · HTML"
    )


#  Launch 
if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        share=True,    # set share=True to get a public HuggingFace URL
                        # so anyone on the internet can use your app
    )

