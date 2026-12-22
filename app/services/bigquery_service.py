from __future__ import annotations

from pathlib import Path
import pandas as pd


class LocalBigQueryService:
    """Локальна емуляція завантаження в BigQuery (збереження у Parquet/CSV)."""

    def __init__(self, warehouse_dir: Path = Path("data/warehouse")) -> None:
        self.warehouse_dir = warehouse_dir
        self.warehouse_dir.mkdir(parents=True, exist_ok=True)

    def load_dataframe(self, df: pd.DataFrame, table_name: str) -> Path:
        target = self.warehouse_dir / f"{table_name}.csv"
        df.to_csv(target, index=False)
        return target