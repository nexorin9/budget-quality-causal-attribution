"""HTML visualization generator for causal attribution reports.

Generates self-contained single-file HTML reports with embedded CSS and SVG charts:
- Causal DAG visualization (SVG from Graphviz)
- Attribution bar chart
- EWMA control chart
- Sensitivity analysis radar chart

No external dependencies — all CSS and charts are embedded inline.
"""

import io
import math
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

# For DAG visualization
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

# For chart generation
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from engine.dag_builder import CausalDAGBuilder
from engine.ewma_engine import EWMAChartResult, batch_ewma_analysis
from engine.sensitivity_analysis import SensitivityReport


# =============================================================================
# Color scheme (hospital-friendly)
# =============================================================================

COLORS = {
    "primary": "#1a5276",       # Deep blue - headers
    "secondary": "#2980b9",     # Medium blue - accents
    "success": "#27ae60",       # Green - positive
    "danger": "#e74c3c",        # Red - negative/warning
    "warning": "#f39c12",       # Orange - caution
    "info": "#3498db",          # Light blue - info
    "light": "#ecf0f1",         # Light gray - backgrounds
    "dark": "#2c3e50",          # Dark gray - text
    "behavior": "#D4E6F1",      # Light blue - behavior nodes
    "quality": "#D5E8D4",       # Light green - quality nodes
    "finance": "#FFE6CC",       # Light orange - finance nodes
    "resource": "#F3D2A2",      # Orange yellow - resource nodes
    "patient": "#E1D5E7",       # Light purple - patient nodes
    "behavior_border": "#2980b9",
    "quality_border": "#27ae60",
    "finance_border": "#e67e22",
    "resource_border": "#d35400",
    "patient_border": "#8e44ad",
}


# =============================================================================
# DAG SVG generation
# =============================================================================

def _generate_dag_svg(
    dag_builder: Optional[CausalDAGBuilder],
    width: int = 800,
    height: int = 600,
) -> str:
    """Generate SVG visualization of the causal DAG.

    Uses hierarchical layout similar to Graphviz dot.
    """
    if dag_builder is None or not HAS_NETWORKX:
        return _placeholder_svg("因果DAG图", width, height, "无可用数据")

    graph = dag_builder.graph
    config = dag_builder.config
    dot_config = config.get("dot_config", {})
    type_colors = dot_config.get("type_colors", {})
    node_attrs_cfg = dot_config.get("node_attrs", {})

    # Build adjacency list for layered layout
    nodes_by_type: Dict[str, List[str]] = {}
    for node_id, attrs in graph.nodes(data=True):
        ntype = attrs.get("type", "unknown")
        if ntype not in nodes_by_type:
            nodes_by_type[ntype] = []
        nodes_by_type[ntype].append(node_id)

    # Define layer order
    layer_order = ["patient", "resource", "behavior", "quality", "finance"]
    layers = []
    for layer_type in layer_order:
        if layer_type in nodes_by_type:
            layers.append((layer_type, nodes_by_type[layer_type]))

    if not layers:
        return _placeholder_svg("因果DAG图", width, height, "无节点数据")

    # Calculate node positions (hierarchical layout)
    node_positions: Dict[str, Tuple[float, float]] = {}
    margin_x = 60
    margin_y = 50
    node_width = 120
    node_height = 40
    layer_gap_y = 80

    current_y = margin_y
    for layer_type, nodes in layers:
        n_nodes = len(nodes)
        total_width = n_nodes * node_width + (n_nodes - 1) * 30
        start_x = margin_x + (width - 2 * margin_x - total_width) / 2 + node_width / 2

        for i, node_id in enumerate(nodes):
            x = start_x + i * (node_width + 30)
            node_positions[node_id] = (x, current_y)

        current_y += node_height + layer_gap_y

    # Build SVG
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        f'  <defs>',
        f'    <marker id="arrowhead" markerWidth="10" markerHeight="7" '
        f'      refX="9" refY="3.5" orient="auto">',
        f'      <polygon points="0 0, 10 3.5, 0 7" fill="#334455"/>',
        f'    </marker>',
        f'  </defs>',
        f'  <rect width="{width}" height="{height}" fill="#fafafa"/>',
    ]

    # Draw edges first (behind nodes)
    for from_node, to_node, edge_attrs in graph.edges(data=True):
        if from_node not in node_positions or to_node not in node_positions:
            continue
        x1, y1 = node_positions[from_node]
        x2, y2 = node_positions[to_node]

        # Calculate edge endpoints (at node borders)
        if y2 > y1:  # Going down
            x1_str, y1_str = x1, y1 + node_height / 2
            x2_str, y2_str = x2, y2 - node_height / 2
        else:
            x1_str, y1_str = x1, y1 - node_height / 2
            x2_str, y2_str = x2, y2 + node_height / 2

        desc = edge_attrs.get("description", "")
        mid_y = (y1_str + y2_str) / 2

        svg_parts.append(
            f'  <line x1="{x1_str:.1f}" y1="{y1_str:.1f}" '
            f'x2="{x2_str:.1f}" y2="{y2_str:.1f}" '
            f'stroke="#334455" stroke-width="1.5" marker-end="url(#arrowhead)"/>'
        )

        if desc and abs(y2_str - y1_str) > 60:
            svg_parts.append(
                f'  <text x="{x1_str:.1f}" y="{mid_y:.1f}" '
                f'text-anchor="middle" font-size="8" fill="#666" font-family="sans-serif">'
                f'{_escape_svg(desc[:20])}</text>'
            )

    # Draw nodes
    for node_id, attrs in graph.nodes(data=True):
        if node_id not in node_positions:
            continue
        x, y = node_positions[node_id]
        ntype = attrs.get("type", "unknown")
        label = attrs.get("label", node_id)

        fill_color = type_colors.get(ntype, "#E8F4FD")
        border_color = {
            "behavior": COLORS["behavior_border"],
            "quality": COLORS["quality_border"],
            "finance": COLORS["finance_border"],
            "resource": COLORS["resource_border"],
            "patient": COLORS["patient_border"],
        }.get(ntype, "#999")

        x_left = x - node_width / 2
        y_top = y - node_height / 2

        svg_parts.append(
            f'  <rect x="{x_left:.1f}" y="{y_top:.1f}" '
            f'width="{node_width}" height="{node_height}" '
            f'rx="6" ry="6" fill="{fill_color}" stroke="{border_color}" stroke-width="2"/>'
        )
        svg_parts.append(
            f'  <text x="{x:.1f}" y="{y:.1f}" '
            f'text-anchor="middle" dominant-baseline="middle" '
            f'font-size="10" font-family="Microsoft YaHei, sans-serif" '
            f'fill="{COLORS["dark"]}">{_escape_svg(label)}</text>'
        )

    # Legend
    legend_y = height - 30
    legend_items = [
        ("行为变量", COLORS["behavior"], COLORS["behavior_border"]),
        ("质控结果", COLORS["quality"], COLORS["quality_border"]),
        ("财务结果", COLORS["finance"], COLORS["finance_border"]),
        ("资源配置", COLORS["resource"], COLORS["resource_border"]),
        ("患者特征", COLORS["patient"], COLORS["patient_border"]),
    ]
    legend_x = margin_x
    for label, fill, stroke in legend_items:
        svg_parts.append(
            f'  <rect x="{legend_x}" y="{legend_y}" width="16" height="12" '
            f'rx="2" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        )
        svg_parts.append(
            f'  <text x="{legend_x + 20}" y="{legend_y + 10}" '
            f'font-size="9" font-family="Microsoft YaHei, sans-serif" fill="#333">{label}</text>'
        )
        legend_x += 90

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


def _escape_svg(text: str) -> str:
    """Escape special characters for SVG text content."""
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def _placeholder_svg(title: str, width: int, height: int, message: str) -> str:
    """Generate a placeholder SVG when data is unavailable."""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <rect width="{width}" height="{height}" fill="#f5f5f5"/>
  <rect x="10" y="10" width="{width-20}" height="{height-20}" rx="8" fill="none" stroke="#ddd" stroke-width="2" stroke-dasharray="5,5"/>
  <text x="{width/2}" y="{height/2 - 10}" text-anchor="middle" font-size="14" fill="#999" font-family="sans-serif">{title}</text>
  <text x="{width/2}" y="{height/2 + 15}" text-anchor="middle" font-size="12" fill="#bbb" font-family="sans-serif">{message}</text>
</svg>'''


# =============================================================================
# Attribution bar chart
# =============================================================================

def _generate_attribution_chart(attribution_result: Optional[Dict[str, Any]]) -> str:
    """Generate SVG bar chart for attribution percentages."""
    if attribution_result is None:
        return _placeholder_svg("归因分析", 500, 300, "无可用归因数据")

    percentages = attribution_result.get("attribution_percentages", {})
    treatments = attribution_result.get("treatments", [])
    method = attribution_result.get("method", "unknown")
    outcome_label = attribution_result.get("outcome_label", "结果变量")

    if not percentages:
        return _placeholder_svg("归因分析", 500, 300, "无归因百分比数据")

    # Sort by percentage descending
    sorted_items = sorted(percentages.items(), key=lambda x: x[1], reverse=True)
    labels = [_get_short_label(t) for t, _ in sorted_items]
    values = [v for _, v in sorted_items]

    n = len(labels)
    if n == 0:
        return _placeholder_svg("归因分析", 500, 300, "无归因数据")

    # Chart dimensions
    width = 500
    height = 300
    margin_left = 100
    margin_right = 20
    margin_top = 40
    margin_bottom = 60
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    # Find max value for scaling
    max_val = max(values) if values else 100
    if max_val < 1:
        max_val = 100

    bar_width = min(30, chart_width / n - 10)
    bar_gap = (chart_width - bar_width * n) / (n + 1)

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width/2}" y="20" text-anchor="middle" font-size="13" font-weight="bold" fill="#1a5276" font-family="Microsoft YaHei">{outcome_label} - 归因分析</text>',
        f'  <text x="{width/2}" y="36" text-anchor="middle" font-size="10" fill="#888" font-family="sans-serif">方法: {method}</text>',
    ]

    # Y-axis
    svg_parts.append(f'  <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#ccc"/>')

    # Y-axis labels
    for i in range(5):
        y_val = i * 25
        y_pos = height - margin_bottom - (y_val / 100) * chart_height
        svg_parts.append(f'  <text x="{margin_left - 5}" y="{y_pos + 4}" text-anchor="end" font-size="9" fill="#666" font-family="sans-serif">{y_val}%</text>')
        svg_parts.append(f'  <line x1="{margin_left}" y1="{y_pos}" x2="{width - margin_right}" y2="{y_pos}" stroke="#eee" stroke-dasharray="2"/>')

    # Bars
    colors_gradient = ["#e74c3c", "#f39c12", "#3498db", "#27ae60", "#9b59b6", "#1abc9c", "#e67e22", "#2980b9"]
    for i, (label, val) in enumerate(zip(labels, values)):
        bar_x = margin_left + bar_gap + i * (bar_width + bar_gap)
        bar_height = (val / 100) * chart_height
        bar_y = height - margin_bottom - bar_height
        color = colors_gradient[i % len(colors_gradient)]

        svg_parts.append(
            f'  <rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
            f'fill="{color}" rx="3"/>'
        )
        # Percentage label on bar
        if bar_height > 15:
            svg_parts.append(
                f'  <text x="{bar_x + bar_width/2:.1f}" y="{bar_y + 12}" '
                f'text-anchor="middle" font-size="9" fill="white" font-weight="bold" font-family="sans-serif">{val:.1f}%</text>'
            )
        # X-axis label
        svg_parts.append(
            f'  <text x="{bar_x + bar_width/2:.1f}" y="{height - margin_bottom + 15}" '
            f'text-anchor="end" font-size="8" fill="#333" font-family="Microsoft YaHei" '
            f'transform="rotate(-35,{bar_x + bar_width/2:.1f},{height - margin_bottom + 15})">{label}</text>'
        )

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


def _get_short_label(node_id: str) -> str:
    """Get shortened label for display."""
    short_labels = {
        "avg_stay_days": "住院天数",
        "surgery_volume": "手术量",
        "patient_count": "患者数",
        "antibiotic_ddd": "抗菌药强度",
        "avg_cost_per_case": "均次费用",
        "execution_rate": "执行率",
        "surplus_deficit": "结余超支",
        "infection_rate": "院感率",
        "readmission_rate": "再入院率",
        "emr_quality_rate": "病历合格",
        "material_cost": "材料成本",
        "staff_cost": "人员成本",
    }
    return short_labels.get(node_id, node_id[:6])


# =============================================================================
# EWMA control chart
# =============================================================================

def _generate_ewma_chart(ewma_results: Optional[Dict[str, EWMAChartResult]], dept_id: str = "D001") -> str:
    """Generate SVG EWMA control chart."""
    if ewma_results is None or dept_id not in ewma_results:
        return _placeholder_svg("EWMA控制图", 500, 300, "无可用EWMA数据")

    result = ewma_results[dept_id]

    width = 500
    height = 300
    margin_left = 50
    margin_right = 20
    margin_top = 40
    margin_bottom = 40
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    n = result.n_observations
    ewma_values = result.ewma_values
    ucl = result.ucl
    lcl = result.lcl
    center = result.center_line
    indicator = result.indicator
    status = result.status

    if n == 0:
        return _placeholder_svg("EWMA控制图", width, height, "无观测数据")

    # Calculate ranges
    all_vals = ewma_values + [ucl, lcl, center]
    min_val = min(all_vals)
    max_val = max(all_vals)
    val_range = max_val - min_val
    if val_range < 1e-10:
        val_range = 1

    def to_y(val: float) -> float:
        return height - margin_bottom - ((val - min_val) / val_range) * chart_height

    def to_x(i: int) -> float:
        return margin_left + (i / max(n - 1, 1)) * chart_width

    status_colors = {"normal": "#27ae60", "warning": "#f39c12", "out_of_control": "#e74c3c"}
    status_color = status_colors.get(status, "#999")

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width/2}" y="18" text-anchor="middle" font-size="12" font-weight="bold" fill="#1a5276" font-family="Microsoft YaHei">{_get_short_label(indicator)} - EWMA控制图 ({dept_id})</text>',
        f'  <text x="{width/2}" y="33" text-anchor="middle" font-size="10" fill="{status_color}" font-family="sans-serif">状态: {status.upper()}</text>',
    ]

    # Control limit lines and labels
    for val, line_type in [(ucl, "UCL"), (lcl, "LCL"), (center, "CL")]:
        y = to_y(val)
        color = "#e74c3c" if line_type != "CL" else "#3498db"
        svg_parts.append(f'  <line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}" stroke="{color}" stroke-width="1" stroke-dasharray="4,2"/>')
        svg_parts.append(f'  <text x="{margin_left - 3}" y="{y + 3}" text-anchor="end" font-size="8" fill="{color}" font-family="sans-serif">{line_type}: {val:.2f}</text>')

    # Grid lines
    for i in range(n):
        x = to_x(i)
        svg_parts.append(f'  <line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{height - margin_bottom}" stroke="#f0f0f0"/>')

    # Data line (EWMA)
    points = [f"{to_x(i):.1f},{to_y(v):.1f}" for i, v in enumerate(ewma_values)]
    if points:
        svg_parts.append(f'  <polyline points="{" ".join(points)}" fill="none" stroke="#2980b9" stroke-width="2"/>')

    # Drift points (out of control)
    for dp in result.drift_points:
        ewma_val = dp["ewma_value"]
        direction = dp["direction"]
        x = to_x(list(result.ewma_values).index(ewma_val)) if ewma_val in ewma_values else margin_left + chart_width / 2
        y = to_y(ewma_val)
        color = "#e74c3c" if direction == "up" else "#27ae60"
        svg_parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')

    # X-axis labels (show first, middle, last)
    for i in [0, n // 2, n - 1]:
        x = to_x(i)
        svg_parts.append(f'  <text x="{x:.1f}" y="{height - margin_bottom + 15}" text-anchor="middle" font-size="8" fill="#666" font-family="sans-serif">T{i + 1}</text>')

    # Legend
    legend_items = [
        ("EWMA值", "#2980b9"),
        ("漂移点", "#e74c3c"),
        ("控制限", "#f39c12"),
    ]
    legend_x = margin_left + 10
    for label, color in legend_items:
        svg_parts.append(f'  <circle cx="{legend_x}" cy="{height - 10}" r="4" fill="{color}"/>')
        svg_parts.append(f'  <text x="{legend_x + 8}" y="{height - 6}" font-size="8" fill="#666" font-family="sans-serif">{label}</text>')
        legend_x += 70

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


# =============================================================================
# Sensitivity radar chart
# =============================================================================

def _generate_sensitivity_chart(sensitivity_result: Optional[SensitivityReport]) -> str:
    """Generate SVG radar chart for sensitivity analysis."""
    if sensitivity_result is None:
        return _placeholder_svg("敏感性分析", 400, 350, "无可用敏感性数据")

    treatments = sensitivity_result.sensitivity_results
    if not treatments:
        return _placeholder_svg("敏感性分析", 400, 350, "无敏感性数据")

    width = 400
    height = 350
    center_x = width / 2
    center_y = height / 2 - 20
    max_radius = min(width, height) / 2 - 60

    # Prepare data
    n = len(treatments)
    if n > 8:
        treatments = treatments[:8]  # Limit to 8 for readability
        n = 8

    angle_step = 2 * math.pi / n

    # E-value thresholds
    robust_threshold = sensitivity_result.e_value_threshold_robust
    moderate_threshold = sensitivity_result.e_value_threshold_moderate

    def e_value_to_radius(e_value: float) -> float:
        """Map E-value to radius (cap at 3.0 = max_radius)."""
        # E-value range: 1.0 to ~3.0+ maps to 0 to max_radius
        capped = min(e_value, 3.0)
        return (capped - 1.0) / 2.0 * max_radius

    def point_coord(angle: float, radius: float) -> Tuple[float, float]:
        return (
            center_x + radius * math.cos(angle - math.pi / 2),
            center_y + radius * math.sin(angle - math.pi / 2),
        )

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{center_x}" y="20" text-anchor="middle" font-size="12" font-weight="bold" fill="#1a5276" font-family="Microsoft YaHei">敏感性分析 - E-value雷达图</text>',
    ]

    # Draw concentric circles (grid)
    for r_frac in [0.25, 0.5, 0.75, 1.0]:
        r = max_radius * r_frac
        svg_parts.append(
            f'  <circle cx="{center_x}" cy="{center_y}" r="{r:.1f}" '
            f'fill="none" stroke="#ddd" stroke-width="1"/>'
        )
        # Label
        e_val = 1.0 + r_frac * 2.0
        svg_parts.append(
            f'  <text x="{center_x + r + 3}" y="{center_y + 3}" '
            f'font-size="8" fill="#999" font-family="sans-serif">{e_val:.1f}</text>'
        )

    # Draw axes
    for i, t in enumerate(treatments):
        angle = i * angle_step
        x, y = point_coord(angle, max_radius)
        svg_parts.append(
            f'  <line x1="{center_x}" y1="{center_y}" x2="{x:.1f}" y2="{y:.1f}" stroke="#ccc"/>'
        )
        # Label
        label = _get_short_label(t.treatment)
        label_x, label_y = point_coord(angle, max_radius + 20)
        svg_parts.append(
            f'  <text x="{label_x:.1f}" y="{label_y:.1f}" '
            f'text-anchor="middle" font-size="8" fill="#333" font-family="Microsoft YaHei">{label}</text>'
        )

    # Draw robust threshold circle
    robust_r = e_value_to_radius(robust_threshold)
    svg_parts.append(
        f'  <circle cx="{center_x}" cy="{center_y}" r="{robust_r:.1f}" '
        f'fill="rgba(39, 174, 96, 0.1)" stroke="#27ae60" stroke-width="2" stroke-dasharray="4"/>'
    )

    # Draw data polygon
    points = []
    for i, t in enumerate(treatments):
        r = e_value_to_radius(t.e_value)
        x, y = point_coord(i * angle_step, r)
        points.append(f"{x:.1f},{y:.1f}")

    if points:
        svg_parts.append(
            f'  <polygon points="{" ".join(points)}" '
            f'fill="rgba(41, 128, 185, 0.3)" stroke="#2980b9" stroke-width="2"/>'
        )

    # Draw data points
    for i, t in enumerate(treatments):
        r = e_value_to_radius(t.e_value)
        x, y = point_coord(i * angle_step, r)
        color = "#27ae60" if t.conclusion == "robust" else "#f39c12" if t.conclusion == "moderate_sensitivity" else "#e74c3c"
        svg_parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')

    # Legend
    legend_items = [
        ("稳健 (E≥{:.1f})".format(robust_threshold), "#27ae60"),
        ("中等 (E≥{:.1f})".format(moderate_threshold), "#f39c12"),
        ("敏感 (E<{:.1f})".format(moderate_threshold), "#e74c3c"),
    ]
    legend_y = height - 15
    legend_x = 30
    for label, color in legend_items:
        svg_parts.append(f'  <circle cx="{legend_x}" cy="{legend_y}" r="4" fill="{color}"/>')
        svg_parts.append(f'  <text x="{legend_x + 8}" y="{legend_y + 3}" font-size="8" fill="#666" font-family="sans-serif">{label}</text>')
        legend_x += 110

    svg_parts.append('</svg>')
    return "\n".join(svg_parts)


# =============================================================================
# HTML page assembly
# =============================================================================

def _build_html(
    dag_svg: str,
    attribution_svg: str,
    ewma_svg: str,
    sensitivity_svg: str,
    title: str,
    subtitle: Optional[str],
    metadata: Dict[str, Any],
) -> str:
    """Build the complete HTML page."""

    css = """
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    body {
        font-family: "Microsoft YaHei", "PingFang SC", -apple-system, sans-serif;
        background: #f8f9fa;
        color: #2c3e50;
        line-height: 1.6;
    }
    .container {
        max-width: 1200px;
        margin: 0 auto;
        padding: 20px;
    }
    .header {
        background: linear-gradient(135deg, #1a5276 0%, #2980b9 100%);
        color: white;
        padding: 30px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .header h1 {
        font-size: 24px;
        margin-bottom: 8px;
    }
    .header .subtitle {
        font-size: 14px;
        opacity: 0.9;
    }
    .header .meta {
        margin-top: 12px;
        font-size: 12px;
        opacity: 0.7;
    }
    .grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
        margin-bottom: 20px;
    }
    .grid-full {
        grid-column: 1 / -1;
    }
    .card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .card h2 {
        font-size: 16px;
        color: #1a5276;
        margin-bottom: 16px;
        padding-bottom: 10px;
        border-bottom: 2px solid #ecf0f1;
    }
    .card .chart-container {
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 200px;
    }
    .card .chart-container svg {
        max-width: 100%;
        height: auto;
    }
    .summary-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .summary-box h2 {
        font-size: 16px;
        margin-bottom: 12px;
        border-bottom: none;
        padding-bottom: 0;
    }
    .summary-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 15px;
    }
    .summary-item {
        background: rgba(255,255,255,0.2);
        padding: 12px;
        border-radius: 8px;
    }
    .summary-item .label {
        font-size: 12px;
        opacity: 0.9;
    }
    .summary-item .value {
        font-size: 20px;
        font-weight: bold;
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #999;
        font-size: 12px;
    }
    .footer a {
        color: #3498db;
        text-decoration: none;
    }
    @media (max-width: 768px) {
        .grid {
            grid-template-columns: 1fr;
        }
        .header {
            padding: 20px;
        }
        .header h1 {
            font-size: 20px;
        }
    }
    """

    # Build metadata summary
    summary_items = []
    for key, val in metadata.items():
        if val is not None:
            if isinstance(val, float):
                summary_items.append(f'<div class="summary-item"><div class="label">{key}</div><div class="value">{val:.2f}</div></div>')
            else:
                summary_items.append(f'<div class="summary-item"><div class="label">{key}</div><div class="value">{val}</div></div>')

    summary_html = ""
    if summary_items:
        summary_html = f'''
        <div class="summary-box">
            <h2>分析概览</h2>
            <div class="summary-grid">
                {"".join(summary_items)}
            </div>
        </div>
        '''

    subtitle_html = f'<div class="subtitle">{subtitle}</div>' if subtitle else ""
    generated_at = metadata.get("generated_at", "N/A")

    html_parts = [
        f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>{css}</style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{title}</h1>
            {subtitle_html}
            <div class="meta">生成时间: {generated_at}</div>
        </div>

        {summary_html}

        <div class="grid">
            <div class="card">
                <h2>因果DAG图</h2>
                <div class="chart-container">
                    {dag_svg}
                </div>
            </div>
            <div class="card">
                <h2>归因分析</h2>
                <div class="chart-container">
                    {attribution_svg}
                </div>
            </div>
            <div class="card">
                <h2>EWMA控制图</h2>
                <div class="chart-container">
                    {ewma_svg}
                </div>
            </div>
            <div class="card">
                <h2>敏感性分析</h2>
                <div class="chart-container">
                    {sensitivity_svg}
                </div>
            </div>
        </div>

        <div class="footer">
            由 budget-quality-causal-attribution 生成 | 预算-质量因果归因反事实系统
        </div>
    </div>
</body>
</html>"""
    ]
    html = "\n".join(html_parts)
    return html


# =============================================================================
# Main API
# =============================================================================

def generate_html_report(
    output_path: str,
    dag_builder: Optional[CausalDAGBuilder] = None,
    attribution_result: Optional[Dict[str, Any]] = None,
    ewma_results: Optional[Dict[str, EWMAChartResult]] = None,
    sensitivity_result: Optional[SensitivityReport] = None,
    title: str = "预算-质量因果归因报告",
    subtitle: Optional[str] = None,
    default_dept: str = "D001",
) -> str:
    """Generate a self-contained HTML report with DAG, attribution, EWMA, and sensitivity charts.

    Args:
        output_path: Path to save the HTML file.
        dag_builder: CausalDAGBuilder instance for DAG visualization.
        attribution_result: Result from AttributionEngine.decompose_effects().
        ewma_results: Dict of dept_id -> EWMAChartResult from batch_ewma_analysis().
        sensitivity_result: SensitivityReport from SensitivityAnalyzer.worst_case_confounder().
        title: Report title.
        subtitle: Optional subtitle (e.g., department or quarter).
        default_dept: Default department ID for EWMA chart display.

    Returns:
        Path to the generated HTML file.
    """
    from datetime import datetime

    # Generate SVG components
    dag_svg = _generate_dag_svg(dag_builder)
    attribution_svg = _generate_attribution_chart(attribution_result)
    ewma_svg = _generate_ewma_chart(ewma_results, default_dept)
    sensitivity_svg = _generate_sensitivity_chart(sensitivity_result)

    # Build metadata
    metadata: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if attribution_result:
        outcome_label = attribution_result.get("outcome_label", "")
        if outcome_label:
            metadata["分析结果"] = outcome_label
        treatments_count = len(attribution_result.get("treatments", []))
        metadata["治疗变量数"] = str(treatments_count)

    if ewma_results and default_dept in ewma_results:
        ewma = ewma_results[default_dept]
        metadata["当前EWMA"] = ewma.current_ewma
        metadata["控制状态"] = ewma.status

    if sensitivity_result:
        metadata["稳健变量数"] = str(sensitivity_result.robust_count)
        metadata["敏感变量数"] = str(sensitivity_result.fragile_count)

    # Build and save HTML
    html_content = _build_html(
        dag_svg=dag_svg,
        attribution_svg=attribution_svg,
        ewma_svg=ewma_svg,
        sensitivity_svg=sensitivity_svg,
        title=title,
        subtitle=subtitle,
        metadata=metadata,
    )

    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path_obj, "w", encoding="utf-8") as f:
        f.write(html_content)

    return str(output_path_obj)


