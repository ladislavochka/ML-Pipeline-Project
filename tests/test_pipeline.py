from app.ingestion.data_generator import generate_revenue_dataset
from app.models.anomaly_detector import detect_anomalies
from app.models.revenue_forecaster import forecast_daily_revenue
from app.processing.data_processor import aggregate_daily_revenue, clean_and_enrich_data


def test_end_to_end_local_pipeline() -> None:
    raw = generate_revenue_dataset(days=60, seed=123)
    cleaned = clean_and_enrich_data(raw)
    scored = detect_anomalies(cleaned, contamination=0.05)

    assert "is_anomaly" in scored.columns
    assert int(scored["is_anomaly"].sum()) > 0

    daily = aggregate_daily_revenue(scored)
    forecast = forecast_daily_revenue(daily, horizon_days=7)

    assert len(forecast) == 7
    assert (forecast["predicted_revenue"] >= 0).all()