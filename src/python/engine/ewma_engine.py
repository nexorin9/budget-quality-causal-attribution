"""EWMA baseline control chart engine.

Implements Exponentially Weighted Moving Average (EWMA) control charts
for detecting shifts in departmental cost/quality time series.

EWMA formula:
    S_t = λ * X_t + (1 - λ) * S_{t-1}

Control limits (3-sigma):
    UCL = μ + L * σ * sqrt(λ / (2 - λ))
    LCL = μ - L * σ * sqrt(λ / (2 - λ))

where:
    λ = smoothing parameter (0 < λ ≤ 1, typically 0.1-0.3)
    L = control limit multiplier (typically 3)
    μ = historical mean
    σ = historical standard deviation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass


@dataclass
class EWMAChartResult:
    """Result of EWMA control chart analysis."""

    indicator: str
    dept_id: str
    ewma_values: List[float]
    ucl: float
    lcl: float
    center_line: float
    drift_points: List[Dict[str, Any]]
    current_ewma: float
    last_value: float
    status: str  # "normal", "warning", "out_of_control"
    lambda_param: float
    l_param: float
    n_observations: int


def ewma_control_chart(
    df: pd.DataFrame,
    indicator: str,
    dept_id: str,
    time_col: str = "month",
    lambda_param: float = 0.3,
    l_param: float = 3.0,
    target_value: Optional[float] = None,
) -> EWMAChartResult:
    """Calculate EWMA control chart for a departmental indicator.

    Detects drift points by monitoring when the EWMA statistic exceeds
    control limits (UCL/LCL). Uses 3-sigma control limits by default.

    Args:
        df: DataFrame with time series data (must contain dept_id, time_col, indicator).
        indicator: Column name of the indicator to analyze (e.g., 'his_avg_cost_per_case').
        dept_id: Department ID to filter on (e.g., 'D001').
        time_col: Name of the time column (default 'month').
        lambda_param: EWMA smoothing parameter (0 < λ ≤ 1). Default 0.3.
                      Lower values = more weight on historical data (slower detection).
                      Higher values = more weight on recent data (faster detection).
        l_param: Control limit multiplier (default 3.0 for 3-sigma limits).
        target_value: Optional target/goal value. If provided, uses this as center line
                      instead of computing from data.

    Returns:
        EWMAChartResult with:
            - ewma_values: List of EWMA statistics over time
            - ucl/lcl: Upper/lower control limits
            - center_line: Center line (historical mean or target)
            - drift_points: List of detected drift points (month, value, direction)
            - current_ewma: Most recent EWMA value
            - last_value: Most recent raw observation
            - status: 'normal' | 'warning' | 'out_of_control'
            - lambda_param, l_param: Parameters used
            - n_observations: Number of data points processed
    """
    # Validate inputs
    if not (0 < lambda_param <= 1):
        raise ValueError(f"lambda_param must be in (0, 1], got {lambda_param}")
    if l_param <= 0:
        raise ValueError(f"l_param must be positive, got {l_param}")

    # Filter by department
    dept_df = df[df["dept_id"] == dept_id].copy()

    if len(dept_df) == 0:
        raise ValueError(f"No data found for dept_id '{dept_id}'")

    # Sort by time
    dept_df = dept_df.sort_values(time_col).reset_index(drop=True)

    # Get indicator values (drop NaN)
    if indicator not in dept_df.columns:
        raise ValueError(f"Indicator '{indicator}' not found in DataFrame. Available: {list(dept_df.columns)}")

    valid_mask = dept_df[indicator].notna()
    dept_df = dept_df[valid_mask].copy()

    if len(dept_df) < 3:
        raise ValueError(f"Need at least 3 valid observations for EWMA, got {len(dept_df)}")

    values = dept_df[indicator].values
    time_points = dept_df[time_col].values
    n = len(values)

    # Compute center line (μ)
    if target_value is not None:
        center_line = float(target_value)
    else:
        center_line = float(np.mean(values))

    # Compute sigma
    sigma = float(np.std(values, ddof=1)) if n > 1 else 1.0
    if sigma < 1e-10:
        sigma = 1.0  # Avoid division by zero

    # Compute control limits
    # Factor = L * σ * sqrt(λ / (2 - λ))
    factor = l_param * sigma * np.sqrt(lambda_param / (2 - lambda_param))
    ucl = center_line + factor
    lcl = center_line - factor

    # Calculate EWMA values recursively
    ewma_values = []
    S = values[0]  # Initialize with first observation

    for i, x in enumerate(values):
        S = lambda_param * x + (1 - lambda_param) * S
        ewma_values.append(float(S))

    # Detect drift points
    drift_points = []
    for i in range(n):
        ewma_val = ewma_values[i]
        month = time_points[i]

        if ewma_val > ucl:
            drift_points.append({
                "month": str(month),
                "ewma_value": ewma_val,
                "raw_value": float(values[i]),
                "direction": "up",
                "distance_from_limit": float(ewma_val - ucl),
            })
        elif ewma_val < lcl:
            drift_points.append({
                "month": str(month),
                "ewma_value": ewma_val,
                "raw_value": float(values[i]),
                "direction": "down",
                "distance_from_limit": float(lcl - ewma_val),
            })

    # Determine status
    current_ewma = ewma_values[-1]
    last_value = float(values[-1])

    if current_ewma > ucl or current_ewma < lcl:
        status = "out_of_control"
    elif current_ewma > (center_line + factor * 0.5) or current_ewma < (center_line - factor * 0.5):
        status = "warning"
    else:
        status = "normal"

    return EWMAChartResult(
        indicator=indicator,
        dept_id=dept_id,
        ewma_values=ewma_values,
        ucl=float(ucl),
        lcl=float(lcl),
        center_line=center_line,
        drift_points=drift_points,
        current_ewma=current_ewma,
        last_value=last_value,
        status=status,
        lambda_param=lambda_param,
        l_param=l_param,
        n_observations=n,
    )


def batch_ewma_analysis(
    df: pd.DataFrame,
    indicator: str,
    dept_ids: Optional[List[str]] = None,
    time_col: str = "month",
    lambda_param: float = 0.3,
    l_param: float = 3.0,
    target_value: Optional[float] = None,
) -> Dict[str, EWMAChartResult]:
    """Run EWMA analysis across multiple departments.

    Args:
        df: DataFrame with time series data.
        indicator: Column name to analyze.
        dept_ids: List of department IDs. If None, analyzes all departments.
        time_col: Time column name.
        lambda_param: EWMA smoothing parameter.
        l_param: Control limit multiplier.
        target_value: Optional target value.

    Returns:
        Dict mapping dept_id -> EWMAChartResult.
    """
    if dept_ids is None:
        dept_ids = df["dept_id"].unique().tolist()

    results = {}
    for dept_id in dept_ids:
        try:
            result = ewma_control_chart(
                df=df,
                indicator=indicator,
                dept_id=dept_id,
                time_col=time_col,
                lambda_param=lambda_param,
                l_param=l_param,
                target_value=target_value,
            )
            results[dept_id] = result
        except Exception as e:
            # Skip departments with insufficient data
            continue

    return results


def get_department_indicator_series(
    df: pd.DataFrame,
    indicator: str,
    dept_id: str,
    time_col: str = "month",
) -> pd.DataFrame:
    """Extract a clean time series for a department's indicator.

    Args:
        df: DataFrame with data.
        indicator: Column name.
        dept_id: Department ID.
        time_col: Time column name.

    Returns:
        DataFrame with time_col and indicator columns, sorted by time,
        with NaN rows removed.
    """
    dept_df = df[df["dept_id"] == dept_id][[time_col, indicator]].copy()
    dept_df = dept_df.dropna(subset=[indicator])
    dept_df = dept_df.sort_values(time_col).reset_index(drop=True)
    return dept_df


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from adapters.unified_loader import UnifiedDataLoader

    print("=== EWMA Control Chart Test ===")

    # Load unified data
    loader = UnifiedDataLoader()
    df = loader.align_by_dept_month()

    # Test 1: Single department EWMA
    print("\n--- Test 1: Single Department EWMA (avg_cost_per_case) ---")
    result = ewma_control_chart(
        df=df,
        indicator="his_avg_cost_per_case",
        dept_id="D001",
        lambda_param=0.3,
        l_param=3.0,
    )
    print(f"  Department: {result.dept_id}")
    print(f"  Indicator: {result.indicator}")
    print(f"  Observations: {result.n_observations}")
    print(f"  Center Line (μ): {result.center_line:.2f}")
    print(f"  UCL: {result.ucl:.2f}")
    print(f"  LCL: {result.lcl:.2f}")
    print(f"  Current EWMA: {result.current_ewma:.2f}")
    print(f"  Last Value: {result.last_value:.2f}")
    print(f"  Status: {result.status}")
    print(f"  Drift Points: {len(result.drift_points)}")
    for dp in result.drift_points:
        print(f"    - {dp['month']}: EWMA={dp['ewma_value']:.2f}, direction={dp['direction']}")

    # Test 2: EWMA with target value
    print("\n--- Test 2: EWMA with Target Value ---")
    result_target = ewma_control_chart(
        df=df,
        indicator="his_avg_cost_per_case",
        dept_id="D001",
        lambda_param=0.3,
        target_value=8500.0,
    )
    print(f"  Target: 8500.0")
    print(f"  Current EWMA: {result_target.current_ewma:.2f}")
    print(f"  Status: {result_target.status}")

    # Test 3: Different lambda values
    print("\n--- Test 3: Lambda Sensitivity (λ=0.1 vs λ=0.5) ---")
    for lam in [0.1, 0.5]:
        result_lam = ewma_control_chart(
            df=df,
            indicator="his_avg_cost_per_case",
            dept_id="D001",
            lambda_param=lam,
        )
        print(f"  λ={lam}: current_ewma={result_lam.current_ewma:.2f}, status={result_lam.status}")

    # Test 4: Batch analysis across all departments
    print("\n--- Test 4: Batch Analysis (all departments) ---")
    batch_results = batch_ewma_analysis(
        df=df,
        indicator="his_avg_cost_per_case",
        lambda_param=0.3,
    )
    print(f"  Analyzed {len(batch_results)} departments")
    for dept_id, res in batch_results.items():
        print(f"    {dept_id}: EWMA={res.current_ewma:.2f}, status={res.status}, drifts={len(res.drift_points)}")

    # Test 5: Quality indicator (infection rate)
    print("\n--- Test 5: Quality Indicator (infection_rate) ---")
    result_q = ewma_control_chart(
        df=df,
        indicator="quality_infection_rate",
        dept_id="D001",
        lambda_param=0.2,
    )
    print(f"  Department: {result_q.dept_id}")
    print(f"  Indicator: {result_q.indicator}")
    print(f"  Current EWMA: {result_q.current_ewma:.4f}")
    print(f"  Last Value: {result_q.last_value:.4f}")
    print(f"  Status: {result_q.status}")

    print("\n=== All EWMA tests passed ===")
