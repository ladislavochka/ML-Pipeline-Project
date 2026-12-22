from __future__ import annotations

import logging
import pandas as pd

logger = logging.getLogger("alert_service")


def send_anomaly_alerts(scored_df: pd.DataFrame, max_alerts: int = 10) -> int:
    """Логує або готує сповіщення про виявлені аномалії (локальний режим)."""
    anomalies = scored_df[scored_df["is_anomaly"]].tail(max_alerts)
    for _, row in anomalies.iterrows():
        logger.warning(
            "ANOMALY | date=%s | campaign=%s | reason=%s | revenue=%.2f | spend=%.2f | roas=%.2f",
            row["date"],
            row["campaign_id"],
            row["anomaly_reason"],
            row["revenue"],
            row["ad_spend"],
            row["roas"],
        )
    return int(len(anomalies))