from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def generate_revenue_dataset(
    days: int = 365,
    campaigns: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Генерує синтетичні щоденні дані рекламних кампаній із трендом, сезонністю та аномаліями."""
    if campaigns is None:
        campaigns = ["cmp_brand_search", "cmp_video_yt", "cmp_display_rtb", "cmp_retargeting"]

    rng = np.random.default_rng(seed)
    end_date = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end_date, periods=days, freq="D")

    base_profiles = {
        "cmp_brand_search": (18000, 0.055, 0.09, 0.42, 1.35),
        "cmp_video_yt": (45000, 0.018, 0.04, 0.22, 1.55),
        "cmp_display_rtb": (60000, 0.012, 0.03, 0.16, 1.40),
        "cmp_retargeting": (14000, 0.048, 0.12, 0.35, 1.85),
    }

    rows: list[dict[str, object]] = []
    day_idx = np.arange(days, dtype=float)

    for campaign_id in campaigns:
        base_imp, base_ctr, base_cvr, base_cpc, roas_mult = base_profiles.get(
            campaign_id, (25000, 0.025, 0.05, 0.30, 1.45)
        )

        # Річна та тижнева сезонність + легкий тренд
        yearly_wave = 1.0 + 0.18 * np.sin(2 * np.pi * day_idx / 365.25 - np.pi / 2)
        weekly_wave = np.where(dates.dayofweek >= 5, 0.84, 1.06)
        trend = np.linspace(0.95, 1.12, days)

        impressions = rng.poisson(
            lam=np.clip(base_imp * yearly_wave * weekly_wave * trend, 1000, None)
        ).astype(float)

        ctr_noisy = np.clip(rng.normal(base_ctr, base_ctr * 0.12, days), 0.002, 0.25)
        clicks = np.maximum(np.round(impressions * ctr_noisy), 1.0)

        cpc_noisy = np.clip(rng.normal(base_cpc, base_cpc * 0.10, days), 0.05, 10.0)
        ad_spend = np.round(clicks * cpc_noisy, 2)

        cvr_noisy = np.clip(rng.normal(base_cvr, base_cvr * 0.15, days), 0.005, 0.45)
        conversions = rng.poisson(lam=np.maximum(clicks * cvr_noisy, 0.5)).astype(float)

        avg_order_value = rng.normal(48.0, 4.0, days)
        revenue = np.round(conversions * avg_order_value * roas_mult, 2)

        # Контрольовані аномалії для перевірки Isolation Forest
        anomaly_indices = rng.choice(np.arange(30, days - 7), size=6, replace=False)

        # 1. Різке падіння доходу
        revenue[anomaly_indices[0]] *= 0.22
        # 2. Неочікуване зростання витрат (помилка ставок/бюджету)
        ad_spend[anomaly_indices[1]] *= 3.4
        # 3. Різке падіння показів (збій доставки реклами)
        impressions[anomaly_indices[2]] *= 0.18
        clicks[anomaly_indices[2]] = max(1.0, round(clicks[anomaly_indices[2]] * 0.18))
        # 4. Аномальний стрибок конверсій
        conversions[anomaly_indices[3]] = int(conversions[anomaly_indices[3]] * 4.5)
        revenue[anomaly_indices[3]] = round(revenue[anomaly_indices[3]] * 3.8, 2)
        # 5. Ще одне падіння доходу при збережених витратах
        revenue[anomaly_indices[4]] *= 0.30
        # 6. Сплеск витрат без конверсій
        ad_spend[anomaly_indices[5]] *= 2.8

        for i in range(days):
            imp = float(impressions[i])
            clk = float(clicks[i])
            conv = float(conversions[i])
            spend = float(ad_spend[i])
            rev = float(revenue[i])

            rows.append(
                {
                    "date": dates[i].strftime("%Y-%m-%d"),
                    "campaign_id": campaign_id,
                    "impressions": int(imp),
                    "clicks": int(clk),
                    "conversions": int(conv),
                    "ad_spend": round(spend, 2),
                    "revenue": round(rev, 2),
                    "ctr": round(clk / imp if imp > 0 else 0.0, 6),
                    "cpc": round(spend / clk if clk > 0 else 0.0, 4),
                    "conversion_rate": round(conv / clk if clk > 0 else 0.0, 6),
                }
            )

    df = pd.DataFrame(rows).sort_values(["date", "campaign_id"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ad revenue dataset.")
    parser.add_argument("--days", type=int, default=365, help="Number of days to generate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/generated/revenue_data.csv"),
        help="Output CSV file path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_revenue_dataset(days=args.days, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()