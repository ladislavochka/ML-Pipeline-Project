from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
    "date",
    "campaign_id",
    "impressions",
    "clicks",
    "conversions",
    "ad_spend",
    "revenue",
]


def clean_and_enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    """Очищає сирі дані кампаній, перевіряє пропуски та додає похідні метрики."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date", "campaign_id"]).copy()

    numeric_cols = ["impressions", "clicks", "conversions", "ad_spend", "revenue"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0)
        cleaned[col] = cleaned[col].clip(lower=0.0)

    cleaned = cleaned.sort_values(["campaign_id", "date"]).reset_index(drop=True)

    # Перерахунок метрик безпечно (без ділення на нуль)
    cleaned["ctr"] = (cleaned["clicks"] / cleaned["impressions"].replace(0, pd.NA)).fillna(0.0)
    cleaned["cpc"] = (cleaned["ad_spend"] / cleaned["clicks"].replace(0, pd.NA)).fillna(0.0)
    cleaned["conversion_rate"] = (
        cleaned["conversions"] / cleaned["clicks"].replace(0, pd.NA)
    ).fillna(0.0)
    cleaned["roas"] = (cleaned["revenue"] / cleaned["ad_spend"].replace(0, pd.NA)).fillna(0.0)
    cleaned["profit"] = cleaned["revenue"] - cleaned["ad_spend"]

    # Ковзні ознаки для виявлення локальних відхилень
    rolling_rev = cleaned.groupby("campaign_id")["revenue"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    cleaned["revenue_vs_ma7_ratio"] = (
        cleaned["revenue"] / rolling_rev.replace(0, pd.NA)
    ).fillna(1.0)

    return cleaned


def aggregate_daily_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегує дані по днях для прогнозування часового ряду."""
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            ad_spend=("ad_spend", "sum"),
            revenue=("revenue", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["roas"] = (daily["revenue"] / daily["ad_spend"].replace(0, pd.NA)).fillna(0.0)
    return daily