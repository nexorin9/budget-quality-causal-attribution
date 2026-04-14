"""Report generators for causal attribution analysis.

This module provides various output formats for attribution results:
- CLI: Colored terminal output with ASCII tables
- HTML: Interactive visualization with charts
- Counterfactual: Natural language counterfactual narratives
"""

from .cli_reporter import generate_attribution_report, generate_ewma_report
from .counterfactual_reporter import (
    generate_counterfactual_report,
    generate_counterfactual_summary,
)

__all__ = [
    "generate_attribution_report",
    "generate_ewma_report",
    "generate_counterfactual_report",
    "generate_counterfactual_summary",
]
