"""HIS data loader adapter."""

import pandas as pd
from pathlib import Path
from typing import Optional


class HisDataLoader:
    """Load and filter HIS (Hospital Information System) monthly data."""

    REQUIRED_COLUMNS = [
        "dept_id",
        "dept_name",
        "month",
        "patient_count",
        "avg_stay_days",
        "surgery_volume",
        "avg_cost_per_case",
        "total_cost",
    ]

    def __init__(self, data_path: Optional[str] = None):
        """Initialize loader with path to HIS CSV file.

        Args:
            data_path: Path to his_monthly.csv. If None, uses default path
                       relative to project root.
        """
        if data_path is None:
            # Default to project_root/data/his_monthly.csv
            project_root = Path(__file__).parent.parent.parent.parent
            data_path = project_root / "data" / "his_monthly.csv"
        self.data_path = Path(data_path)
        self._df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        """Load HIS data from CSV and validate required columns.

        Returns:
            DataFrame with HIS data.

        Raises:
            FileNotFoundError: If CSV file doesn't exist.
            ValueError: If required columns are missing.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"HIS data file not found: {self.data_path}")

        df = pd.read_csv(self.data_path)

        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"HIS data missing required columns: {missing_cols}")

        self._df = df
        return df

    @property
    def df(self) -> pd.DataFrame:
        """Get loaded DataFrame, loading if necessary."""
        if self._df is None:
            self.load()
        return self._df

    def filter_by_dept(self, dept_id: str) -> pd.DataFrame:
        """Filter data by department ID.

        Args:
            dept_id: Department ID (e.g., 'D001').

        Returns:
            Filtered DataFrame.
        """
        return self.df[self.df["dept_id"] == dept_id]

    def filter_by_dept_name(self, dept_name: str) -> pd.DataFrame:
        """Filter data by department name (partial match supported).

        Args:
            dept_name: Department name (e.g., '心内科').

        Returns:
            Filtered DataFrame.
        """
        return self.df[self.df["dept_name"].str.contains(dept_name, na=False)]

    def filter_by_month_range(
        self, start_month: str, end_month: str
    ) -> pd.DataFrame:
        """Filter data by month range (inclusive).

        Args:
            start_month: Start month in YYYY-MM format.
            end_month: End month in YYYY-MM format.

        Returns:
            Filtered DataFrame.
        """
        return self.df[
            (self.df["month"] >= start_month) & (self.df["month"] <= end_month)
        ]

    def get_dept_ids(self) -> list[str]:
        """Get list of all department IDs."""
        return sorted(self.df["dept_id"].unique().tolist())

    def get_months(self) -> list[str]:
        """Get list of all months in chronological order."""
        return sorted(self.df["month"].unique().tolist())

    def get_summary_stats(self) -> dict:
        """Get summary statistics for the dataset.

        Returns:
            Dict with record count, dept count, month range.
        """
        return {
            "record_count": len(self.df),
            "dept_count": self.df["dept_id"].nunique(),
            "months": len(self.df["month"].unique()),
            "start_month": self.df["month"].min(),
            "end_month": self.df["month"].max(),
        }
