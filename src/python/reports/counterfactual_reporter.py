"""Counterfactual scenario report generator.

Generates narrative-style reports answering "如果X保持不变，Y会怎样变化" —
comparing observed outcomes to counterfactual outcomes under do-operator interventions.
"""

import sys
import shutil
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from .cli_reporter import (
    Colors, get_terminal_size, supports_color, colorize,
    risk_color, format_percentage, generate_header,
)


# Treatment node label mappings (Chinese defaults for hospital context)
DEFAULT_TREATMENT_LABELS: Dict[str, str] = {
    "avg_stay_days": "平均住院天数",
    "surgery_volume": "手术量",
    "avg_cost_per_case": "均次费用",
    "material_cost": "材料成本",
    "staff_cost": "人员成本",
    "bed_turnover": "床位周转率",
    "infection_rate": "院感发生率",
    "readmission_rate": "非计划再入院率",
    "antibiotic_ddd": "抗菌药物强度",
    "emr_quality_rate": "病历合格率",
    "patient_count": "患者数量",
    "budget_executed": "预算执行额",
    "surplus_deficit": "结余/超支",
    "nurse_ratio": "护士配比",
    "equipment_utilization": "设备利用率",
}

# Outcome label mappings
DEFAULT_OUTCOME_LABELS: Dict[str, str] = {
    "avg_cost_per_case": "均次费用",
    "infection_rate": "院感发生率",
    "readmission_rate": "非计划再入院率",
    "surplus_deficit": "结余/超支",
    "patient_satisfaction": "患者满意度",
    "mortality_rate": "死亡率",
    "reoperation_rate": "再手术率",
    "antibiotic_ddd": "抗菌药物强度",
}


def _get_label(node_id: str, labels: Optional[Dict[str, str]] = None) -> str:
    """Get Chinese label for a node ID."""
    if labels and node_id in labels:
        return labels[node_id]
    return DEFAULT_TREATMENT_LABELS.get(node_id, node_id)


def _get_outcome_label(node_id: str, labels: Optional[Dict[str, str]] = None) -> str:
    """Get Chinese label for an outcome node."""
    if labels and node_id in labels:
        return labels[node_id]
    return DEFAULT_OUTCOME_LABELS.get(node_id, node_id)


def _get_terminal_width() -> int:
    """Get current terminal width, capped at 100 for readability."""
    size = shutil.get_terminal_size(fallback=(80, 24))
    return min(size.columns, 100)


def _make_bar(value: float, max_val: float, length: int = 15) -> str:
    """Make a text bar for a positive/negative value."""
    if abs(max_val) < 1e-10:
        return "░" * length
    ratio = value / max_val if max_val > 0 else 0.0
    filled = int(abs(ratio) * length)
    bar = "█" * filled + "░" * (length - filled)
    prefix = "+" if value >= 0 else "-"
    return prefix + bar


def _narrative_statement(
    treatment: str,
    treatment_label: str,
    outcome_label: str,
    observed: float,
    counterfactual: float,
    effect: float,
    effect_pct: float,
    intervention_value: float,
    intervention_original: float,
) -> str:
    """Generate a natural language narrative for a single treatment.

    Format: "如果{treatment}维持在{value}（而非当前的{current}），
             则{outcome}将从{observed}变为{counterfactual}（变化{effect_pct}%）"
    """
    # Determine direction
    if effect > 0:
        direction = "上升"
    elif effect < 0:
        direction = "下降"
    else:
        direction = "基本不变"

    # Format numbers
    def fmt(v: float, decimals: int = 2) -> str:
        return f"{v:.{decimals}f}"

    # Format intervention value
    if abs(intervention_original) > 1e-10:
        delta_pct = (intervention_value - intervention_original) / abs(intervention_original) * 100
        if abs(delta_pct) > 1e-10:
            interv_str = f"{intervention_value:.2f}（相比当前值{intervention_original:.2f}，变化{delta_pct:+.1f}%）"
        else:
            interv_str = f"{intervention_value:.2f}"
    else:
        interv_str = f"{intervention_value:.2f}"

    lines = [
        f"  如果 {colorize(treatment_label, Colors.CYAN, bold=True)} 维持在 {colorize(interv_str, Colors.YELLOW)}",
        f"  （而非当前的 {colorize(f'{intervention_original:.2f}', Colors.DIM)}），",
        f"  则 {colorize(outcome_label, Colors.CYAN)} 将从 {colorize(fmt(observed), Colors.WHITE)} "
        f"{direction}至 {colorize(fmt(counterfactual), Colors.WHITE)}，",
        f"  变化幅度：{colorize(f'{effect_pct:+.1f}%', risk_color(abs(effect_pct)), bold=True)}，"
        f"（绝对值变化：{effect:+.4f}）",
    ]
    return "\n".join(lines)


def _comparison_table(
    results: List[Dict[str, Any]],
    outcome_label: str,
    treatment_labels: Optional[Dict[str, str]] = None,
    max_width: Optional[int] = None,
) -> str:
    """Generate an ASCII comparison table: actual vs counterfactual.

    Columns: 变量 | 当前值 | 干预值 | 实际结果 | 反事实结果 | 变化量 | 变化率 | 显著性
    """
    width = max_width or _get_terminal_width()

    # Column widths
    col_names = ["变量", "干预值", "当前结果", "反事实结果", "变化量", "变化率", "显著性"]
    col_widths = [14, 12, 12, 12, 10, 8, 6]
    total = sum(col_widths)

    # Shrink if too wide
    if total > width:
        scale = width / total
        col_widths = [max(4, int(w * scale)) for w in col_widths]

    sep = "+" + "+".join("-" * w for w in col_widths) + "+"

    lines = [sep]

    # Header
    header = "|".join(
        f"{name:^{w}}" for name, w in zip(col_names, col_widths)
    )
    lines.append(f"|{header}|")
    lines.append(sep)

    # Sort by absolute effect descending
    sorted_results = sorted(
        results,
        key=lambda x: abs(x.get("effect_percent") or 0),
        reverse=True,
    )

    for r in sorted_results:
        treatment = r["treatment"]
        label = _get_label(treatment, treatment_labels)

        observed = r.get("observed_mean")
        cf = r.get("counterfactual_mean")
        effect = r.get("effect")
        effect_pct = r.get("effect_percent")
        interv = r.get("intervention_value")
        is_sig = r.get("is_significant", False)

        # Format values
        obs_str = f"{observed:.2f}" if observed is not None else "N/A"
        cf_str = f"{cf:.2f}" if cf is not None else "N/A"
        eff_str = f"{effect:+.4f}" if effect is not None else "N/A"
        pct_str = f"{effect_pct:+.1f}%" if effect_pct is not None else "N/A"
        interv_str = f"{interv:.2f}" if interv is not None else "N/A"

        # Risk coloring for effect percent
        if effect_pct is not None and abs(effect_pct) > 1e-10:
            pct_colored = colorize(pct_str, risk_color(abs(effect_pct)), bold=(abs(effect_pct) >= 20))
        else:
            pct_colored = colorize(pct_str, Colors.DIM)

        # Significance marker
        sig_str = colorize("●", Colors.RED, bold=True) if is_sig else colorize("○", Colors.DIM)

        row_data = [
            label[:col_widths[0]],
            interv_str[:col_widths[1]],
            obs_str[:col_widths[2]],
            cf_str[:col_widths[3]],
            eff_str[:col_widths[4]],
            pct_colored,
            sig_str,
        ]

        cells = []
        for cell, w in zip(row_data, col_widths):
            cells.append(f"{cell:^{w}}")
        lines.append(f"|{'|'.join(cells)}|")
        lines.append(sep)

    return "\n".join(lines)


def _key_findings(
    results: List[Dict[str, Any]],
    outcome_label: str,
    treatment_labels: Optional[Dict[str, str]] = None,
) -> str:
    """Generate key findings section."""
    lines = []
    lines.append(colorize("【关键发现】", Colors.BOLD + Colors.CYAN))

    # Filter significant results
    significant = [r for r in results if r.get("is_significant") and r.get("effect") is not None]

    if not significant:
        lines.append("  未发现显著影响因素（变化率>5%）")
        return "\n".join(lines)

    # Top positive contributor (increases outcome — usually bad for cost)
    positive = sorted(significant, key=lambda x: x.get("effect_percent") or 0, reverse=True)
    # Top negative contributor (decreases outcome)
    negative = sorted(significant, key=lambda x: x.get("effect_percent") or 0)

    if positive:
        top_pos = positive[0]
        top_pos_label = _get_label(top_pos["treatment"], treatment_labels)
        pos_pct = top_pos.get("effect_percent", 0)
        lines.append(
            f"  最大正向驱动：{colorize(top_pos_label, Colors.RED, bold=True)}，"
            f"每增加1单位{outcome_label}将"
            f"{colorize(f'{pos_pct:+.1f}%', Colors.RED)}"
        )

    if negative:
        top_neg = negative[0]
        top_neg_label = _get_label(top_neg["treatment"], treatment_labels)
        neg_pct = top_neg.get("effect_percent", 0)
        lines.append(
            f"  最大负向抑制：{colorize(top_neg_label, Colors.GREEN, bold=True)}，"
            f"每增加1单位{outcome_label}将"
            f"{colorize(f'{neg_pct:+.1f}%', Colors.GREEN)}"
        )

    # Total number of significant factors
    lines.append(f"  共 {colorize(str(len(significant)), Colors.YELLOW, bold=True)} 个因素有显著影响")

    return "\n".join(lines)


def _summary_stats(
    results: List[Dict[str, Any]],
    outcome_label: str,
) -> str:
    """Generate summary statistics section."""
    lines = []
    lines.append(colorize("【统计摘要】", Colors.BOLD + Colors.CYAN))

    valid_results = [r for r in results if r.get("effect") is not None]

    if not valid_results:
        lines.append("  无有效结果")
        return "\n".join(lines)

    effects = [r["effect"] for r in valid_results]
    import numpy as np
    mean_effect = float(np.mean(effects))
    max_effect = float(np.max(effects))
    min_effect = float(np.min(effects))

    # Largest positive and negative effects
    max_r = max(valid_results, key=lambda x: x.get("effect_percent") or 0)
    min_r = min(valid_results, key=lambda x: x.get("effect_percent") or 0)

    lines.append(f"  分析变量数：{len(valid_results)}")
    lines.append(f"  最大正向效应：{max_effect:+.4f}（{max_r['treatment']}）")
    lines.append(f"  最大负向效应：{min_effect:+.4f}（{min_r['treatment']}）")
    lines.append(f"  平均效应：{mean_effect:+.4f}")

    return "\n".join(lines)


def generate_counterfactual_report(
    results: List[Dict[str, Any]],
    outcome: str,
    title: str = "反事实推断分析报告",
    subtitle: Optional[str] = None,
    treatment_labels: Optional[Dict[str, str]] = None,
    outcome_labels: Optional[Dict[str, str]] = None,
    show_narratives: bool = True,
    show_table: bool = True,
    show_findings: bool = True,
) -> str:
    """Generate a complete counterfactual scenario report.

    Args:
        results: List of result dicts from CounterfactualEnumerator.enumerate_treatments().
                 Each dict must contain: treatment, intervention_value, observed_mean,
                 counterfactual_mean, effect, effect_percent, is_significant.
        outcome: Outcome variable node ID (e.g., "avg_cost_per_case").
        title: Report title.
        subtitle: Optional subtitle (e.g., department or quarter).
        treatment_labels: Optional dict mapping node IDs to Chinese labels.
        outcome_labels: Optional dict mapping outcome node IDs to Chinese labels.
        show_narratives: Include narrative "如果...则会..." sections.
        show_table: Include comparison table.
        show_findings: Include key findings section.

    Returns:
        Formatted CLI report string.

    Example:
        >>> from engine.counterfactual_enumerator import CounterfactualEnumerator
        >>> enumerator = CounterfactualEnumerator(engine)
        >>> results = enumerator.enumerate_treatments(outcome="avg_cost_per_case")
        >>> print(generate_counterfactual_report(results, outcome="avg_cost_per_case"))
    """
    width = _get_terminal_width()
    outcome_label = _get_outcome_label(outcome, outcome_labels)

    sections: List[str] = []

    # Header
    sections.append(generate_header(title, subtitle))

    # Overview
    sections.append("")
    sections.append(colorize("【分析概览】", Colors.BOLD + Colors.CYAN))
    sections.append(f"  目标结果变量：{colorize(outcome_label, Colors.WHITE, bold=True)}")

    valid_results = [r for r in results if r.get("effect") is not None]
    sections.append(f"  有效分析变量数：{len(valid_results)} / {len(results)}")

    sig_count = len([r for r in valid_results if r.get("is_significant")])
    sections.append(f"  显著影响因素：{colorize(str(sig_count), Colors.YELLOW if sig_count > 0 else Colors.GREEN, bold=True)} 个（变化率>5%）")

    # Narratives section
    if show_narratives and valid_results:
        sections.append("")
        sections.append(colorize("【反事实叙事】", Colors.BOLD + Colors.CYAN))
        sections.append(f"  以下描述假设将各变量维持在特定值时，{outcome_label}的反事实变化：")

        # Sort by absolute effect
        sorted_results = sorted(
            valid_results,
            key=lambda x: abs(x.get("effect_percent") or 0),
            reverse=True,
        )

        for r in sorted_results[:5]:  # Top 5 most impactful
            treatment_label = _get_label(r["treatment"], treatment_labels)

            # Get current (observed) treatment value for narrative
            observed_t_mean = r.get("observed_treatment_mean", r.get("intervention_value"))
            # The intervention_value is the do-operator value
            interv_value = r.get("intervention_value", 0)

            narrative = _narrative_statement(
                treatment=r["treatment"],
                treatment_label=treatment_label,
                outcome_label=outcome_label,
                observed=r.get("observed_mean", 0),
                counterfactual=r.get("counterfactual_mean", 0),
                effect=r.get("effect", 0),
                effect_pct=r.get("effect_percent", 0),
                intervention_value=interv_value,
                intervention_original=observed_t_mean if observed_t_mean else interv_value,
            )
            sections.append("")
            sections.append(narrative)

    # Comparison table
    if show_table and valid_results:
        sections.append("")
        sections.append(colorize("【实际值 vs 反事实值 对照表】", Colors.BOLD + Colors.CYAN))
        sections.append(_comparison_table(valid_results, outcome_label, treatment_labels, width))

    # Key findings
    if show_findings and valid_results:
        sections.append("")
        sections.append(_key_findings(valid_results, outcome_label, treatment_labels))

    # Summary stats
    sections.append("")
    sections.append(_summary_stats(valid_results, outcome_label))

    # Footer
    sections.append("")
    sections.append(colorize("=" * width, Colors.DIM))
    sections.append(colorize("由 budget-quality-causal-attribution 生成", Colors.DIM))

    return "\n".join(sections)


def generate_counterfactual_summary(
    result: Dict[str, Any],
    outcome: str,
    treatment_labels: Optional[Dict[str, str]] = None,
    outcome_labels: Optional[Dict[str, str]] = None,
) -> str:
    """Generate a brief one-page counterfactual summary.

    Compact version for quick overview — single block of text.

    Args:
        result: Single result dict from do_operation().
        outcome: Outcome variable node ID.
        treatment_labels: Optional label dict.
        outcome_labels: Optional outcome label dict.

    Returns:
        One-paragraph summary string.
    """
    treatment = result.get("treatment", "?")
    treatment_label = _get_label(treatment, treatment_labels)
    outcome_label = _get_outcome_label(outcome, outcome_labels)

    observed = result.get("observed_mean", 0)
    cf = result.get("counterfactual_mean", 0)
    effect = result.get("effect", 0)
    effect_pct = result.get("effect_percent", 0)
    interv = result.get("intervention_value", 0)

    if effect > 0:
        direction = "增加"
    elif effect < 0:
        direction = "减少"
    else:
        direction = "基本不变"

    return (
        f"如果 {treatment_label} 维持在 {interv:.2f}，"
        f"则 {outcome_label} 将从 {observed:.2f} {direction}至 {cf:.2f}，"
        f"变化率为 {effect_pct:+.1f}%（绝对变化：{effect:+.4f}）。"
    )


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Demo with mock data simulating CounterfactualEnumerator output
    mock_results = [
        {
            "treatment": "avg_stay_days",
            "intervention_value": 7.5,
            "observed_mean": 8.2,
            "counterfactual_mean": 7.8,
            "effect": -0.4,
            "effect_percent": -4.9,
            "abs_effect": 0.4,
            "method_used": "linear",
            "n_observations": 120,
            "is_significant": False,
            "observed_treatment_mean": 8.2,
        },
        {
            "treatment": "surgery_volume",
            "intervention_value": 110,
            "observed_mean": 8.2,
            "counterfactual_mean": 9.1,
            "effect": 0.9,
            "effect_percent": 11.0,
            "abs_effect": 0.9,
            "method_used": "linear",
            "n_observations": 120,
            "is_significant": True,
            "observed_treatment_mean": 100,
        },
        {
            "treatment": "material_cost",
            "intervention_value": 5200,
            "observed_mean": 8.2,
            "counterfactual_mean": 8.5,
            "effect": 0.3,
            "effect_percent": 3.7,
            "abs_effect": 0.3,
            "method_used": "linear",
            "n_observations": 120,
            "is_significant": False,
            "observed_treatment_mean": 5000,
        },
        {
            "treatment": "antibiotic_ddd",
            "intervention_value": 45,
            "observed_mean": 8.2,
            "counterfactual_mean": 7.9,
            "effect": -0.3,
            "effect_percent": -3.7,
            "abs_effect": 0.3,
            "method_used": "linear",
            "n_observations": 120,
            "is_significant": False,
            "observed_treatment_mean": 50,
        },
    ]

    custom_labels = {
        "avg_stay_days": "平均住院天数",
        "surgery_volume": "手术量",
        "material_cost": "材料成本",
        "antibiotic_ddd": "抗菌药物强度（DDD）",
        "avg_cost_per_case": "均次费用",
    }

    print("=== Counterfactual Reporter Demo ===\n")
    print(generate_counterfactual_report(
        mock_results,
        outcome="avg_cost_per_case",
        title="反事实推断分析报告 - 内科",
        subtitle="2025年Q4",
        treatment_labels=custom_labels,
    ))

    print("\n\n=== Brief Summary ===\n")
    for r in mock_results:
        print(generate_counterfactual_summary(
            r,
            outcome="avg_cost_per_case",
            treatment_labels=custom_labels,
        ))
