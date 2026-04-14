"""Unified data loader - combines HIS, quality and finance data."""

import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

from .his_loader import HisDataLoader
from .quality_loader import QualityDataLoader
from .finance_loader import FinanceDataLoader


class UnifiedDataLoader:
    """Load and align HIS, quality, and finance data by (dept_id, month).

    Merges all three data sources on (dept_id, month) pairs, filling missing
    entries with NaN. Also ensures dept_name consistency across sources.
    """

    def __init__(
        self,
        his_path: Optional[str] = None,
        quality_path: Optional[str] = None,
        finance_path: Optional[str] = None,
    ):
        """Initialize unified loader with optional custom data paths.

        Args:
            his_path: Path to his_monthly.csv. If None, uses default.
            quality_path: Path to quality_monthly.csv. If None, uses default.
            finance_path: Path to finance_monthly.csv. If None, uses default.
        """
        self.his_loader = HisDataLoader(his_path)
        self.quality_loader = QualityDataLoader(quality_path)
        self.finance_loader = FinanceDataLoader(finance_path)
        self._unified_df: Optional[pd.DataFrame] = None

    def load_all(self) -> pd.DataFrame:
        """Load all three data sources.

        Returns:
            Tuple of (his_df, quality_df, finance_df).
        """
        his_df = self.his_loader.load()
        quality_df = self.quality_loader.load()
        finance_df = self.finance_loader.load()
        return his_df, quality_df, finance_df

    def align_by_dept_month(
        self,
        his_df: Optional[pd.DataFrame] = None,
        quality_df: Optional[pd.DataFrame] = None,
        finance_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Align all data sources by (dept_id, month) and merge into single DataFrame.

        Uses outer join to preserve all dept×month combinations from all sources.
        Fills missing values with NaN. Ensures dept_name consistency (prefers HIS).

        Args:
            his_df: HIS DataFrame. If None, loads from default path.
            quality_df: Quality DataFrame. If None, loads from default path.
            finance_df: Finance DataFrame. If None, loads from default path.

        Returns:
            Merged DataFrame with all columns from all sources, indexed by
            (dept_id, month). Missing values are NaN.
        """
        if his_df is None:
            his_df = self.his_loader.load()
        if quality_df is None:
            quality_df = self.quality_loader.load()
        if finance_df is None:
            finance_df = self.finance_loader.load()

        # Rename columns with prefixes to avoid collisions
        his_cols = {c: f"his_{c}" for c in his_df.columns if c not in ["dept_id", "dept_name", "month"]}
        his_renamed = his_df.rename(columns=his_cols)

        quality_cols = {c: f"quality_{c}" for c in quality_df.columns if c not in ["dept_id", "dept_name", "month"]}
        quality_renamed = quality_df.rename(columns=quality_cols)

        finance_cols = {c: f"finance_{c}" for c in finance_df.columns if c not in ["dept_id", "dept_name", "month"]}
        finance_renamed = finance_df.rename(columns=finance_cols)

        # Start with HIS as base (has dept_name we trust)
        merged = his_renamed.copy()

        # Merge quality data
        merged = merged.merge(
            quality_renamed,
            on=["dept_id", "month"],
            how="outer",
            suffixes=("", "_quality")
        )

        # Drop duplicate dept_name columns from quality if they exist
        quality_dn_cols = [c for c in merged.columns if c.startswith("dept_name_") and c != "dept_name"]
        if quality_dn_cols:
            merged = merged.drop(columns=quality_dn_cols)

        # Merge finance data
        merged = merged.merge(
            finance_renamed,
            on=["dept_id", "month"],
            how="outer",
            suffixes=("", "_finance")
        )

        # Drop duplicate dept_name columns from finance if they exist
        finance_dn_cols = [c for c in merged.columns if c.startswith("dept_name_") and c != "dept_name"]
        if finance_dn_cols:
            merged = merged.drop(columns=finance_dn_cols)

        # Sort by dept_id and month
        merged = merged.sort_values(["dept_id", "month"]).reset_index(drop=True)

        self._unified_df = merged
        return merged

    @property
    def unified_df(self) -> pd.DataFrame:
        """Get unified DataFrame, loading and merging if necessary."""
        if self._unified_df is None:
            self.align_by_dept_month()
        return self._unified_df

    def filter_by_dept(self, dept_id: str) -> pd.DataFrame:
        """Filter unified data by department ID.

        Args:
            dept_id: Department ID (e.g., 'D001').

        Returns:
            Filtered DataFrame.
        """
        return self.unified_df[self.unified_df["dept_id"] == dept_id]

    def filter_by_month_range(
        self, start_month: str, end_month: str
    ) -> pd.DataFrame:
        """Filter unified data by month range (inclusive).

        Args:
            start_month: Start month in YYYY-MM format.
            end_month: End month in YYYY-MM format.

        Returns:
            Filtered DataFrame.
        """
        return self.unified_df[
            (self.unified_df["month"] >= start_month) &
            (self.unified_df["month"] <= end_month)
        ]

    def get_dept_ids(self) -> list[str]:
        """Get list of all department IDs in unified data."""
        return sorted(self.unified_df["dept_id"].unique().tolist())

    def get_months(self) -> list[str]:
        """Get list of all months in chronological order."""
        return sorted(self.unified_df["month"].unique().tolist())

    def get_aligned_count(self) -> dict:
        """Get count of aligned vs unaligned records per source.

        Returns:
            Dict with record counts showing alignment coverage.
        """
        df = self.unified_df
        total = len(df)
        his_records = df["his_patient_count"].notna().sum()
        quality_records = df["quality_infection_rate"].notna().sum()
        finance_records = df["finance_budget_allocated"].notna().sum()

        return {
            "total_dept_month_pairs": total,
            "his_records": int(his_records),
            "quality_records": int(quality_records),
            "finance_records": int(finance_records),
            "complete_records": int(
                (his_records > 0) & (quality_records > 0) & (finance_records > 0)
            ),
        }

    def get_summary_stats(self) -> dict:
        """Get summary statistics for unified dataset.

        Returns:
            Dict with record counts, dept count, month range, alignment coverage.
        """
        aligned = self.get_aligned_count()
        return {
            "total_records": aligned["total_dept_month_pairs"],
            "dept_count": len(self.get_dept_ids()),
            "month_count": len(self.get_months()),
            "start_month": self.unified_df["month"].min(),
            "end_month": self.unified_df["month"].max(),
            "his_aligned": aligned["his_records"],
            "quality_aligned": aligned["quality_records"],
            "finance_aligned": aligned["finance_records"],
            "complete_records": aligned["complete_records"],
        }


if __name__ == "__main__":
    # Simple test
    loader = UnifiedDataLoader()
    merged = loader.align_by_dept_month()
    print(f"Unified records: {len(merged)}")
    print(f"Columns: {list(merged.columns)}")
    print(f"Departments: {loader.get_dept_ids()}")
    print(f"Months: {loader.get_months()}")
    print(f"Alignment: {loader.get_aligned_count()}")
    print(f"Summary: {loader.get_summary_stats()}")
    print(f"\nSample record (first row):")
    print(merged.iloc[0].to_dict())
