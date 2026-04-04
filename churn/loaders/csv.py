"""CSV-backed DataLoader. Loads all six source tables from a directory."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

from churn.protocols import RawData


class CSVDataLoader:
    """
    Loads train or test data from a directory of CSV files.

    Generations are scanned lazily with Polars to avoid loading the 5+ GB file.
    All other tables are read with pandas.
    """

    # Maps RawData key → filename stem pattern
    _TABLES = {
        "users":        "{prefix}_users.csv",
        "properties":   "{prefix}_users_properties.csv",
        "quiz":         "{prefix}_users_quizzes.csv",
        "purchases":    "{prefix}_users_purchases.csv",
        "transactions": "{prefix}_users_transaction_attempts_v1.csv",
    }
    _GENERATIONS_PATTERN = "{prefix}_users_generations.csv"

    def __init__(self, data_dir: str | Path, prefix: str = "train") -> None:
        self._dir = Path(data_dir)
        self._prefix = prefix

    def load(self) -> RawData:
        data: RawData = {}

        for key, pattern in self._TABLES.items():
            path = self._dir / pattern.format(prefix=self._prefix)
            data[key] = pd.read_csv(path, index_col=0, low_memory=False)

        # Generations: lazy Polars scan → collect only what we need downstream
        gen_path = self._dir / self._GENERATIONS_PATTERN.format(prefix=self._prefix)
        data["generations"] = self._load_generations(gen_path)

        return data

    @staticmethod
    def _load_generations(path: Path) -> pd.DataFrame:
        """
        Scans the (potentially 5+ GB) generations CSV with Polars lazy evaluation.
        Reads only the columns needed for feature extraction.
        """
        needed = ["user_id", "generation_id", "created_at", "status",
                  "credit_cost", "generation_type"]
        lf = pl.scan_csv(str(path), infer_schema_length=1000)
        available = [c for c in lf.collect_schema().names() if c in needed]
        return lf.select(available).collect().to_pandas()
