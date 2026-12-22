from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.main import run_pipeline

app = FastAPI(
    title="Revenue Anomaly & Forecasting API",
    version="0.1.0",
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_INPUT = BASE_DIR / "data" / "generated" / "revenue_data.csv"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODEL_PATH = BASE_DIR / "models" / "isolation_forest.joblib"


class PipelineRequest(BaseModel):
    contamination: float = 0.03
    forecast_days: int = 7


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/pipeline/run")
def trigger_pipeline(req: PipelineRequest) -> dict[str, object]:
    if not DATA_INPUT.exists():
        raise HTTPException(status_code=404, detail="Input CSV not found. Run data_generator first.")

    scored_df, forecast_df = run_pipeline(
        input_csv=DATA_INPUT,
        output_dir=DATA_PROCESSED,
        model_path=MODEL_PATH,
        contamination=req.contamination,
        forecast_days=req.forecast_days,
    )
    return {
        "rows_processed": int(len(scored_df)),
        "anomalies_detected": int(scored_df["is_anomaly"].sum()),
        "forecast_days": int(len(forecast_df)),
        "forecast_total": float(forecast_df["predicted_revenue"].sum()),
    }


@app.get("/anomalies")
def get_anomalies(limit: int = 50) -> list[dict[str, object]]:
    scored_path = DATA_PROCESSED / "scored_revenue.csv"
    if not scored_path.exists():
        raise HTTPException(status_code=404, detail="Scored data not found. Run pipeline first.")

    df = pd.read_csv(scored_path)
    anomalies = df[df["is_anomaly"] == True].tail(limit)  # noqa: E712
    return anomalies.to_dict(orient="records")


@app.get("/forecast")
def get_forecast() -> list[dict[str, object]]:
    forecast_path = DATA_PROCESSED / "forecast_revenue.csv"
    if not forecast_path.exists():
        raise HTTPException(status_code=404, detail="Forecast data not found. Run pipeline first.")

    df = pd.read_csv(forecast_path)
    return df.to_dict(orient="records")