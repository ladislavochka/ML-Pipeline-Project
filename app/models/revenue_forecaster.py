from __future__ import annotations

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def forecast_daily_revenue(
    daily_df: pd.DataFrame,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """Будує прогноз щоденного доходу на horizon_days уперед (Holt-Winters з тижневою сезонністю)."""
    ts = daily_df.set_index("date")["revenue"].asfreq("D").ffill()

    use_seasonal = len(ts) >= 21
    if use_seasonal:
        model = ExponentialSmoothing(
            ts,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        )
    else:
        model = ExponentialSmoothing(
            ts,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        )

    fitted = model.fit(optimized=True)
    forecast_values = fitted.forecast(steps=horizon_days)

    last_date = ts.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

    return pd.DataFrame(
        {
            "date": future_dates,
            "predicted_revenue": forecast_values.clip(lower=0.0).round(2).values,
            "model": "Holt-Winters" if use_seasonal else "Holt-Linear",
        }
    )