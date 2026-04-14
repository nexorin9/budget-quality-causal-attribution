"""CLI colored report generator for causal attribution analysis.

Generates terminal-friendly reports with:
- ASCII tables for attribution breakdowns
- Color highlighting for risk levels
- Wide/narrow terminal adaptive layout
"""

import sys
import shutil
from typing import Dict, Any, Optional, List
from dataclasses import dataclass


# ANSI color codes
class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Foreground colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright foreground
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"


@dataclass
class TerminalSize:
    """Terminal dimensions."""
    width: int
    height: int


def get_terminal_size() -> TerminalSize:
    """Get current terminal size, with sensible defaults."""
    size = shutil.get_terminal_size(fallback=(80, 24))
    return TerminalSize(width=size.columns, height=size.lines)


def supports_color() -> bool:
    """Check if terminal supports color output."""
    if not hasattr(sys.stdout, "isatty"):
        return False
    if not sys.stdout.isatty():
        return False
    # Check for Windows
    if sys.platform == "win32":
        import os
        return os.environ.get("ANSICON") is not None or os.environ.get("WT_SESSION") is not None
    return True


def colorize(text: str, color: str, bold: bool = False) -> str:
    """Wrap text with ANSI color codes if terminal supports it."""
    if not supports_color():
        return text
    prefix = Colors.BOLD if bold else ""
    return f"{prefix}{color}{text}{Colors.RESET}"


def risk_color(percentage: float) -> str:
    """Return color based on risk/contribution level."""
    if percentage >= 30:
        return Colors.BRIGHT_RED
    elif percentage >= 20:
        return Colors.YELLOW
    elif percentage >= 10:
        return Colors.BRIGHT_CYAN
    else:
        return Colors.GREEN


def format_percentage(pct: float, decimals: int = 1) -> str:
    """Format percentage with consistent decimal places."""
    return f"{pct:.{decimals}f}%"


def generate_header(title: str, subtitle: Optional[str] = None) -> str:
    """Generate a styled report header."""
    term_size = get_terminal_size()
    width = min(term_size.width, 80)
    separator = "=" * width

    lines = [
        separator,
        colorize(f"{title:^{width}}", Colors.CYAN, bold=True),
    ]

    if subtitle:
        lines.append(colorize(f"{subtitle:^{width}}", Colors.DIM))

    lines.append(separator)
    return "\n".join(lines)


def generate_attribution_table(
    result: Dict[str, Any],
    max_width: Optional[int] = None,
) -> str:
    """Generate ASCII table for attribution breakdown.

    Args:
        result: AttributionEngine.decompose_effects() output
        max_width: Maximum table width (default: terminal width, max 80)

    Returns:
        Formatted ASCII table string
    """
    term_size = get_terminal_size()
    width = min(max_width or term_size.width, 80)

    # Determine column widths based on available width
    # Layout: rank | treatment | label | direct | indirect | total | attr% | risk
    col_names = ["排名", "变量", "标签", "直接效应", "间接效应", "总效应", "归因%", "风险"]
    col_widths = [4, 18, 12, 10, 10, 10, 8, 6]
    total_cols = sum(col_widths)

    # Adjust if table is too wide
    if total_cols > width:
        # Shrink proportionally
        scale = width / total_cols
        col_widths = [max(3, int(w * scale)) for w in col_widths]

    def make_bar(pct: float, max_len: int = 10) -> str:
        """Make a simple text bar chart."""
        filled = int((pct / 100.0) * max_len)
        return "█" * filled + "░" * (max_len - filled)

    # Build table rows
    rows: List[List[str]] = []
    rows.append(col_names)

    sorted_treatments = sorted(
        result["attribution_percentages"].items(),
        key=lambda x: x[1],
        reverse=True,
    )

    for rank, (treatment, pct) in enumerate(sorted_treatments, 1):
        direct = result["direct_effects"].get(treatment, 0.0)
        indirect = result["indirect_effects"].get(treatment, 0.0)
        total = result["total_effects"].get(treatment, 0.0)
        label = result.get("treatment_labels", {}).get(treatment, treatment)
        if len(label) > col_widths[2]:
            label = label[:col_widths[2] - 2] + ".."

        # Color risk indicator
        if pct >= 30:
            risk_str = colorize("高", Colors.RED, bold=True)
        elif pct >= 20:
            risk_str = colorize("中", Colors.YELLOW)
        else:
            risk_str = colorize("低", Colors.GREEN)

        # Apply color to percentage
        pct_colored = colorize(format_percentage(pct), risk_color(pct), bold=(pct >= 20))

        row = [
            str(rank),
            treatment[:col_widths[1]],
            label,
            f"{direct:+.4f}"[:col_widths[3]],
            f"{indirect:+.4f}"[:col_widths[4]],
            f"{total:+.4f}"[:col_widths[5]],
            pct_colored,
            risk_str,
        ]
        rows.append(row)

    # Build table string
    lines = []

    # Header separator
    sep = "+" + "+".join("-" * w for w in col_widths) + "+"
    lines.append(sep)

    # Column headers
    header = "|".join(
        f"{name:^{w}}" for name, w in zip(rows[0], col_widths)
    )
    lines.append(f"|{header}|")
    lines.append(sep)

    # Data rows
    for row in rows[1:]:
        cells = []
        for cell, width in zip(row, col_widths):
            cells.append(f"{cell:^{width}}")
        lines.append(f"|{'|'.join(cells)}|")
        lines.append(sep)

    return "\n".join(lines)


def generate_summary_section(result: Dict[str, Any]) -> str:
    """Generate summary section with key metrics."""
    lines = []
    outcome_label = result.get("outcome_label", result.get("outcome", "unknown"))
    method = result.get("method", "unknown")

    lines.append("")
    lines.append(colorize("【归因摘要】", Colors.BOLD + Colors.CYAN))
    lines.append(f"  目标变量: {colorize(outcome_label, Colors.WHITE, bold=True)}")
    lines.append(f"  分析方法: {colorize(method, Colors.WHITE)}")

    total_pct = sum(result["attribution_percentages"].values())
    lines.append(f"  归因完整性: {colorize(f'{total_pct:.1f}%', Colors.GREEN if total_pct > 99 else Colors.YELLOW)}")

    if "mediators" in result and result["mediators"]:
        lines.append(f"  中介变量数: {len(result['mediators'])}")

    # Top contributor
    if result["attribution_percentages"]:
        top = max(result["attribution_percentages"].items(), key=lambda x: x[1])
        top_label = result.get("treatment_labels", {}).get(top[0], top[0])
        lines.append(
            f"  最大贡献因子: {colorize(top_label, Colors.YELLOW, bold=True)} "
            f"({format_percentage(top[1])})"
        )

    return "\n".join(lines)


def generate_effect_breakdown(result: Dict[str, Any]) -> str:
    """Generate direct vs indirect effect breakdown section."""
    lines = []
    lines.append("")
    lines.append(colorize("【效应分解】", Colors.BOLD + Colors.CYAN))

    sorted_treatments = sorted(
        result["attribution_percentages"].items(),
        key=lambda x: x[1],
        reverse=True,
    )

    for treatment, pct in sorted_treatments[:5]:  # Top 5 only
        direct = result["direct_effects"].get(treatment, 0.0)
        indirect = result["indirect_effects"].get(treatment, 0.0)
        total = result["total_effects"].get(treatment, 0.0)
        label = result.get("treatment_labels", {}).get(treatment, treatment)

        # Bar for direct/indirect split
        if abs(total) > 1e-10:
            direct_pct = abs(direct) / abs(total) * 100
            indirect_pct = 100 - direct_pct
        else:
            direct_pct = 50
            indirect_pct = 50

        bar_len = 20
        direct_bar = "▓" * int(direct_pct * bar_len / 100)
        indirect_bar = "░" * int(indirect_pct * bar_len / 100)

        lines.append(f"  {label}:")
        lines.append(
            f"    直接:{colorize(direct_bar, Colors.BLUE)} "
            f"{colorize(f'{direct:.4f}', Colors.BLUE)}"
        )
        lines.append(
            f"    间接:{colorize(indirect_bar, Colors.MAGENTA)} "
            f"{colorize(f'{indirect:.4f}', Colors.MAGENTA)}"
        )

    return "\n".join(lines)


def generate_meditation_paths(result: Dict[str, Any]) -> str:
    """Generate mediation paths section if available."""
    if "mediation_paths" not in result or not result["mediation_paths"]:
        return ""

    lines = []
    lines.append("")
    lines.append(colorize("【中介路径】", Colors.BOLD + Colors.CYAN))

    for treatment, paths in list(result["mediation_paths"].items())[:3]:
        if not paths:
            continue
        label = result.get("treatment_labels", {}).get(treatment, treatment)
        lines.append(f"  {label}:")

        for path in paths[:2]:  # Top 2 paths per treatment
            mediator = path.get("mediator_label", path.get("mediator", "?"))
            effect = path.get("indirect_effect", 0.0)
            lines.append(
                f"    → {mediator}: "
                f"{colorize(f'{effect:+.4f}', Colors.MAGENTA)}"
            )

    return "\n".join(lines)


def generate_risk_warnings(result: Dict[str, Any]) -> str:
    """Generate risk warning section for high-contributing factors."""
    warnings: List[str] = []

    for treatment, pct in result["attribution_percentages"].items():
        if pct >= 30:
            label = result.get("treatment_labels", {}).get(treatment, treatment)
            warnings.append(
                colorize(f"⚠ 高归因风险: {label} 贡献 {format_percentage(pct)}", Colors.RED, bold=True)
            )

    if not warnings:
        return ""

    lines = [""]
    lines.append(colorize("【风险预警】", Colors.BOLD + Colors.RED))
    lines.extend(warnings)
    return "\n".join(lines)


def generate_attribution_report(
    result: Dict[str, Any],
    title: str = "因果归因分析报告",
    subtitle: Optional[str] = None,
    show_paths: bool = False,
) -> str:
    """Generate a complete CLI attribution report.

    Args:
        result: AttributionEngine.decompose_effects() output dictionary.
        title: Report title.
        subtitle: Optional report subtitle (e.g., department name).
        show_paths: Whether to include mediation path details.

    Returns:
        Formatted CLI report string.

    Example:
        >>> from engine.attribution_engine import AttributionEngine
        >>> engine = AttributionEngine(...)
        >>> result = engine.decompose_effects("avg_cost_per_case")
        >>> print(generate_attribution_report(result))
    """
    term_size = get_terminal_size()
    width = min(term_size.width, 80)

    sections: List[str] = []

    # Header
    sections.append(generate_header(title, subtitle))

    # Summary section
    sections.append(generate_summary_section(result))

    # Main attribution table
    sections.append("")
    sections.append(colorize("【归因分解表】", Colors.BOLD + Colors.CYAN))
    sections.append(generate_attribution_table(result, width))

    # Effect breakdown
    sections.append(generate_effect_breakdown(result))

    # Mediation paths (optional)
    if show_paths:
        mediation = generate_meditation_paths(result)
        if mediation:
            sections.append(mediation)

    # Risk warnings
    sections.append(generate_risk_warnings(result))

    # Footer
    sections.append("")
    sections.append(colorize("=" * width, Colors.DIM))
    sections.append(colorize("由 budget-quality-causal-attribution 生成", Colors.DIM))

    return "\n".join(sections)


def generate_ewma_report(
    result: Dict[str, Any],
    indicator_name: str = "指标",
    dept_name: Optional[str] = None,
) -> str:
    """Generate CLI report for EWMA control chart results.

    Args:
        result: EWMA analysis result dict with keys:
            - ewma_values: List of EWMA statistics
            - ucl: Upper control limit
            - lcl: Lower control limit
            - drift_points: List of detected drift point indices
            - current_value: Latest EWMA value
        indicator_name: Name of the indicator being analyzed
        dept_name: Optional department name

    Returns:
        Formatted CLI report string.
    """
    term_size = get_terminal_size()
    width = min(term_size.width, 80)

    sections: List[str] = []

    # Header
    title = f"EWMA控制图 - {indicator_name}"
    subtitle = dept_name if dept_name else None
    sections.append(generate_header(title, subtitle))

    # Summary
    sections.append("")
    sections.append(colorize("【控制图摘要】", Colors.BOLD + Colors.CYAN))
    sections.append(f"  指标名称: {colorize(indicator_name, Colors.WHITE, bold=True)}")
    if dept_name:
        sections.append(f"  科室: {colorize(dept_name, Colors.WHITE)}")

    ucl = result.get("ucl", 0)
    lcl = result.get("lcl", 0)
    current = result.get("current_value", 0)

    sections.append(f"  控制上限(UCL): {colorize(f'{ucl:.4f}', Colors.RED)}")
    sections.append(f"  控制下限(LCL): {colorize(f'{lcl:.4f}', Colors.BLUE)}")
    sections.append(f"  当前EWMA值: {colorize(f'{current:.4f}', Colors.YELLOW if current > ucl or current < lcl else Colors.GREEN)}")

    # Drift points
    drift_points = result.get("drift_points", [])
    if drift_points:
        sections.append("")
        sections.append(colorize("【漂移检测】", Colors.BOLD + Colors.YELLOW))
        sections.append(f"  检测到 {colorize(str(len(drift_points)), Colors.RED, bold=True)} 个漂移点:")
        sections.append(f"  漂移位置: {[f'第{i+1}期' for i in drift_points]}")
    else:
        sections.append("")
        sections.append(colorize("【漂移检测】无明显漂移", Colors.GREEN))

    # Simple sparkline
    ewma_values = result.get("ewma_values", [])
    if ewma_values:
        sections.append("")
        sections.append(colorize("【趋势图】", Colors.BOLD + Colors.CYAN))
        # Normalize to 0-100 range for display
        min_val = min(ewma_values)
        max_val = max(ewma_values)
        val_range = max_val - min_val if max_val != min_val else 1

        sparkline = ""
        for v in ewma_values[-20:]:  # Last 20 points
            normalized = (v - min_val) / val_range
            if normalized > 0.8:
                sparkline += Colors.RED + "▲"
            elif normalized < 0.2:
                sparkline += Colors.BLUE + "▼"
            else:
                sparkline += Colors.GREEN + "●"
        sections.append(f"  {sparkline}{Colors.RESET}")
        sections.append(f"  {'最小':<6} {'最大':<6} {'当前':<6}")
        sections.append(f"  {min_val:<6.2f} {max_val:<6.2f} {current:<6.2f}")

    # Footer
    sections.append("")
    sections.append(colorize("=" * width, Colors.DIM))
    sections.append(colorize("由 budget-quality-causal-attribution 生成", Colors.DIM))

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Demo with mock data
    mock_result = {
        "outcome": "avg_cost_per_case",
        "outcome_label": "均次费用",
        "method": "path_analysis",
        "treatments": ["surgery_volume", "avg_stay_days", "material_cost"],
        "treatment_labels": {
            "surgery_volume": "手术量",
            "avg_stay_days": "平均住院天数",
            "material_cost": "材料成本",
        },
        "attribution_percentages": {
            "surgery_volume": 35.5,
            "avg_stay_days": 28.3,
            "material_cost": 36.2,
        },
        "direct_effects": {
            "surgery_volume": 0.45,
            "avg_stay_days": -0.22,
            "material_cost": 0.38,
        },
        "indirect_effects": {
            "surgery_volume": 0.12,
            "avg_stay_days": 0.08,
            "material_cost": 0.15,
        },
        "total_effects": {
            "surgery_volume": 0.57,
            "avg_stay_days": -0.14,
            "material_cost": 0.53,
        },
        "mediators": ["infection_rate"],
    }

    print("=== CLI Reporter Demo ===\n")
    print(generate_attribution_report(mock_result, show_paths=False))

    # EWMA demo
    print("\n\n")
    ewma_result = {
        "ewma_values": [0.1, 0.15, 0.18, 0.22, 0.35, 0.42, 0.38, 0.40, 0.45, 0.50],
        "ucl": 0.48,
        "lcl": 0.05,
        "current_value": 0.50,
        "drift_points": [4, 8],
    }
    print(generate_ewma_report(ewma_result, "院感率", "内科"))
