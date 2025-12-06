# YouTube Monetization Modeler

**Goal:** Predict estimated YouTube ad revenue (USD) per video using a regression pipeline and serve predictions via a Streamlit web app.

## What you get
- `run_pipeline.py` — end-to-end pipeline: EDA artifacts, preprocessing, model comparison, final model saved, metrics and plots.
- `streamlit_app.py` — Streamlit UI to run manual or batch predictions.
- `content_monetization_outputs/` — output folder (created by the script) with:
  - `final_pipeline_joblib.pkl` (trained pipeline)
  - `test_metrics.csv`
  - `model_cv_comparison.csv`
  - `target_distribution.png`, `residuals_vs_predicted.png`, etc.

## Quick start (Windows / Mac / Linux)

1. Create & activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate
   # macOS / Linux
   source .venv/bin/activate
