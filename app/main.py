from __future__ import annotations

import argparse
import os
from pathlib import Path
import pandas as pd

from app.models.anomaly_detector import detect_anomalies
from app.models.revenue_forecaster import forecast_daily_revenue
from app.processing.data_processor import aggregate_daily_revenue, clean_and_enrich_data


def run_pipeline(
    input_csv: Path,
    output_dir: Path,
    model_path: Path,
    contamination: float = 0.03,
    forecast_days: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = pd.read_csv(input_csv)
    clean_df = clean_and_enrich_data(raw_df)
    scored_df = detect_anomalies(
        clean_df,
        contamination=contamination,
        model_path=model_path,
    )

    daily_df = aggregate_daily_revenue(scored_df)
    forecast_df = forecast_daily_revenue(daily_df, horizon_days=forecast_days)

    output_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(output_dir / "scored_revenue.csv", index=False)
    forecast_df.to_csv(output_dir / "forecast_revenue.csv", index=False)

    anomaly_count = int(scored_df["is_anomaly"].sum())
    print(f"Processed rows: {len(scored_df)} | Anomalies detected: {anomaly_count}")
    print(f"Forecast saved ({forecast_days} days) -> {output_dir / 'forecast_revenue.csv'}")
    return scored_df, forecast_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local revenue anomaly & forecast pipeline.")
    parser.add_argument("--input", type=Path, default=Path("data/generated/revenue_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-path", type=Path, default=Path("models/isolation_forest.joblib"))
    parser.add_argument(
        "--contamination",
        type=float,
        default=float(os.getenv("ANOMALY_CONTAMINATION", "0.03")),
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=int(os.getenv("FORECAST_DAYS", "7")),
    )
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        output_dir=args.output_dir,
        model_path=args.model_path,
        contamination=args.contamination,
        forecast_days=args.forecast_days,
    )


if __name__ == "__main__":
    main()