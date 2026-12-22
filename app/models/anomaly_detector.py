from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "impressions",
    "clicks",
    "conversions",
    "ad_spend",
    "revenue",
    "ctr",
    "cpc",
    "conversion_rate",
    "roas",
    "revenue_vs_ma7_ratio",
]


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
    random_state: int = 42,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Навчає Isolation Forest (або завантажує збережений) і повертає DataFrame з оцінками."""
    result = df.copy()
    X = result[FEATURE_COLUMNS].fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    preds = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)

    result["anomaly_score"] = scores
    result["is_anomaly"] = preds == -1
    result["anomaly_reason"] = result.apply(_classify_reason, axis=1)

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": scaler, "model": model, "features": FEATURE_COLUMNS}, model_path)

    return result


def _classify_reason(row: pd.Series) -> str:
    if not row["is_anomaly"]:
        return "normal"
    if row["revenue_vs_ma7_ratio"] < 0.55:
        return "revenue_drop"
    if row["roas"] < 0.6:
        return "spend_spike_low_roas"
    if row["revenue_vs_ma7_ratio"] > 2.2:
        return "revenue_or_conversion_spike"
    return "multivariate_drift"