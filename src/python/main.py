#!/usr/bin/env python3
"""Budget-Quality Causal Attribution System — Main Entry Point.

Supports:
- Attribution analysis: python main.py --outcome avg_cost_per_case --method path_analysis --output cli
- Counterfactual inference: python main.py --treatment surgery_volume --value +10% --outcome avg_cost_per_case --output cli
- EWMA control charts: python main.py --ewma --dept D001 --indicator avg_cost_per_case --output cli
- DAG export: python main.py --dag --output dot
- Sensitivity analysis: python main.py --sensitivity --outcome avg_cost_per_case --output json

Usage:
    python main.py --help
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

# Add this directory to path for imports
_main_dir = Path(__file__).parent.resolve() if Path(__file__).name != "<stdin>" else Path.cwd()
if str(_main_dir) not in sys.path:
    sys.path.insert(0, str(_main_dir))

from adapters.unified_loader import UnifiedDataLoader
from engine import (
    CausalDAGBuilder,
    DoOperatorEngine,
    CounterfactualEnumerator,
    AttributionEngine,
    ewma_control_chart,
    batch_ewma_analysis,
)
from engine.sensitivity_analysis import SensitivityAnalyzer
from reports import (
    generate_attribution_report,
    generate_ewma_report,
    generate_counterfactual_report,
)
from reports.html_visualizer import generate_html_report


# =============================================================================
# Output modes
# =============================================================================

def output_cli(text: str) -> None:
    """Output text to CLI (stdout)."""
    print(text)


def output_json(data: Any, indent: int = 2) -> None:
    """Output data as JSON to stdout."""
    print(json.dumps(data, ensure_ascii=False, indent=indent, default=_json_serializer))


def _json_serializer(obj: Any) -> Any:
    """Custom JSON serializer for non-serializable objects."""
    if hasattr(obj, "__dataclass_fields__"):
        # Dataclass — convert to dict
        return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "dict"):
        return obj.dict
    if isinstance(obj, (set, frozenset)):
        return sorted(list(obj))
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "__str__"):
        return str(obj)
    return repr(obj)


def output_html(path: str, content: str) -> None:
    """Save HTML content to file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"HTML report saved to: {path}")


# =============================================================================
# Core analysis functions
# =============================================================================

def run_attribution(
    outcome: str,
    method: str,
    dept_id: Optional[str],
    treatments: Optional[List[str]],
) -> Dict[str, Any]:
    """Run attribution analysis."""
    # Load data
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    # Filter by department if specified
    if dept_id and dept_id != "all":
        data = data[data["dept_id"] == dept_id].copy()

    # Create engines
    do_engine = DoOperatorEngine(dag_builder, data)
    attr_engine = AttributionEngine(engine=do_engine)

    # Run decomposition
    result = attr_engine.decompose_effects(
        outcome=outcome,
        treatments=treatments,
        method=method,
    )

    # Attach engine summary info
    result["_meta"] = {
        "outcome": outcome,
        "method": method,
        "dept_filter": dept_id,
        "n_records": len(data),
        "dag_summary": dag_builder.summary(),
        "timestamp": datetime.now().isoformat(),
    }

    return result


def run_counterfactual(
    treatment: str,
    value: str,
    outcome: str,
    dept_id: Optional[str],
    output_format: str,
) -> Dict[str, Any]:
    """Run counterfactual inference (single treatment)."""
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    if dept_id and dept_id != "all":
        data = data[data["dept_id"] == dept_id].copy()

    engine = DoOperatorEngine(dag_builder, data)
    result = engine.do_operation(
        treatment=treatment,
        value=value,
        outcome=outcome,
        method="linear",
    )

    result["_meta"] = {
        "treatment": treatment,
        "value": value,
        "outcome": outcome,
        "dept_filter": dept_id,
        "n_records": len(data),
        "timestamp": datetime.now().isoformat(),
    }

    return result


def run_counterfactual_enumerate(
    outcome: str,
    treatments: Optional[List[str]],
    dept_id: Optional[str],
    top_k: Optional[int],
) -> List[Dict[str, Any]]:
    """Enumerate all counterfactual scenarios."""
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    if dept_id and dept_id != "all":
        data = data[data["dept_id"] == dept_id].copy()

    engine = DoOperatorEngine(dag_builder, data)
    enumerator = CounterfactualEnumerator(engine)

    results = enumerator.enumerate_treatments(
        outcome=outcome,
        treatments=treatments,
        method="linear",
        sort_by="abs_effect",
    )

    if top_k is not None:
        results = results[:top_k]

    return results


def run_ewma(
    dept_id: str,
    indicator: str,
    lambda_param: float,
) -> Dict[str, Any]:
    """Run EWMA control chart analysis."""
    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    result = ewma_control_chart(
        df=data,
        indicator=indicator,
        dept_id=dept_id,
        lambda_param=lambda_param,
    )

    return {
        "indicator": result.indicator,
        "dept_id": result.dept_id,
        "ewma_values": result.ewma_values,
        "ucl": result.ucl,
        "lcl": result.lcl,
        "center_line": result.center_line,
        "current_ewma": result.current_ewma,
        "last_value": result.last_value,
        "status": result.status,
        "drift_points": result.drift_points,
        "lambda_param": result.lambda_param,
        "l_param": result.l_param,
        "n_observations": result.n_observations,
        "timestamp": datetime.now().isoformat(),
    }


def run_sensitivity(
    outcome: str,
    method: str,
    dept_id: Optional[str],
) -> Dict[str, Any]:
    """Run sensitivity analysis."""
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    if dept_id and dept_id != "all":
        data = data[data["dept_id"] == dept_id].copy()

    do_engine = DoOperatorEngine(dag_builder, data)
    attr_engine = AttributionEngine(engine=do_engine)
    sens_analyzer = SensitivityAnalyzer(attribution_engine=attr_engine)

    report = sens_analyzer.worst_case_confounder(
        outcome=outcome,
        method=method,
    )

    return sens_analyzer._report_to_dict(report)


def run_dag_export() -> str:
    """Export DAG in DOT format."""
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()
    return dag_builder.to_dot()


def run_dag_to_svg(output_path: str) -> str:
    """Render DAG to SVG file.

    Args:
        output_path: Path to save the SVG file.

    Returns:
        Path to the saved SVG file.
    """
    from reports.html_visualizer import _generate_dag_svg

    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    # Use the HTML visualizer's built-in SVG generator (no external dependencies)
    svg_content = _generate_dag_svg(dag_builder, width=900, height=650)

    # Save to file
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path_obj, "w", encoding="utf-8") as f:
        f.write(svg_content)
    return str(output_path_obj)


# =============================================================================
# HTML report generation
# =============================================================================

def generate_full_html_report(
    output_path: str,
    outcome: str,
    method: str,
    dept_id: str,
    default_dept: str = "D001",
) -> str:
    """Generate full HTML report with all visualizations."""
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    if dept_id and dept_id != "all":
        data = data[data["dept_id"] == dept_id].copy()

    do_engine = DoOperatorEngine(dag_builder, data)
    attr_engine = AttributionEngine(engine=do_engine)

    # Attribution result
    attr_result = attr_engine.decompose_effects(outcome=outcome, method=method)

    # EWMA results (batch)
    ewma_results = batch_ewma_analysis(
        df=data,
        indicator="his_avg_cost_per_case",
        lambda_param=0.3,
    )

    # Sensitivity
    sens_analyzer = SensitivityAnalyzer(attribution_engine=attr_engine)
    sens_report = sens_analyzer.worst_case_confounder(outcome=outcome, method=method)

    # Generate HTML
    path = generate_html_report(
        output_path=output_path,
        dag_builder=dag_builder,
        attribution_result=attr_result,
        ewma_results=ewma_results,
        sensitivity_result=sens_report,
        title="预算-质量因果归因报告",
        subtitle=f"科室: {dept_id} | 结果变量: {outcome}",
        default_dept=default_dept,
    )

    return path


# =============================================================================
# CLI argument parsing
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="预算-质量因果归因反事实系统 — CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 归因分析（CLI输出）
  python main.py --outcome avg_cost_per_case --method path_analysis --output cli

  # 归因分析（JSON输出）
  python main.py --outcome avg_cost_per_case --method path_analysis --output json

  # 归因分析（HTML报告）
  python main.py --outcome avg_cost_per_case --method path_analysis --output html --html-path report.html

  # 反事实推断（单变量）
  python main.py --counterfactual --treatment surgery_volume --value +10%% --outcome avg_cost_per_case --output cli

  # 反事实枚举（多变量）
  python main.py --enumerate --outcome avg_cost_per_case --top-k 5 --output cli

  # EWMA控制图
  python main.py --ewma --dept D001 --indicator avg_cost_per_case --output cli

  # DAG导出
  python main.py --dag --output dot

  # 敏感性分析
  python main.py --sensitivity --outcome avg_cost_per_case --output json
        """,
    )

    # Mode selection (mutually exclusive groups via subparsers-like structure)
    mode = parser.add_argument_group("分析模式（至少选择一种）")
    mode.add_argument("--outcome", type=str, default=None,
                      help="结果变量节点ID（如 avg_cost_per_case）")
    mode.add_argument("--treatment", type=str, default=None,
                      help="治疗/处理变量节点ID（如 surgery_volume）")
    mode.add_argument("--counterfactual", action="store_true",
                      help="执行反事实推断模式")
    mode.add_argument("--enumerate", action="store_true",
                      help="枚举所有治疗变量的反事实场景")
    mode.add_argument("--ewma", action="store_true",
                      help="执行EWMA控制图分析")
    mode.add_argument("--dag", action="store_true",
                      help="导出因果DAG")
    mode.add_argument("--sensitivity", action="store_true",
                      help="执行敏感性分析")

    # Analysis parameters
    params = parser.add_argument_group("分析参数")
    params.add_argument("--method", type=str, default="path_analysis",
                        choices=["path_analysis", "counterfactual", "variance_decomposition"],
                        help="归因分解方法（默认 path_analysis）")
    params.add_argument("--value", type=str, default="+10%",
                        help="反事实干预值（如 +10%%、-5%%、100、+15%%）")
    params.add_argument("--treatments", type=str, default=None,
                        help="逗号分隔的治疗变量列表（如 surgery_volume,avg_stay_days）")
    params.add_argument("--top-k", type=int, default=None,
                        help="仅返回前k个最显著的反事实结果")
    params.add_argument("--indicator", type=str, default="his_avg_cost_per_case",
                        help="EWMA分析的指标列名")
    params.add_argument("--lambda", dest="lambda_param", type=float, default=0.3,
                        help="EWMA平滑参数 λ（默认 0.3）")
    params.add_argument("--dept", type=str, default="all",
                        help="科室ID（默认 all，所有科室）")

    # Output parameters
    output = parser.add_argument_group("输出控制")
    output.add_argument("--output", type=str, default="cli",
                        choices=["cli", "json", "html", "dot", "svg"],
                        help="输出格式（默认 cli）")
    output.add_argument("--html-path", type=str, default="report.html",
                        help="HTML输出文件路径（默认 report.html）")
    output.add_argument("--quiet", action="store_true",
                        help="减少输出冗余")

    return parser


# =============================================================================
# Main dispatch
# =============================================================================

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Determine mode
    is_dag_mode = args.dag
    is_counterfactual = args.counterfactual
    is_enumerate = args.enumerate
    is_ewma = args.ewma
    is_sensitivity = args.sensitivity
    is_attribution = args.outcome is not None and not any([is_counterfactual, is_enumerate, is_ewma, is_sensitivity])

    # Parse treatments list
    treatments = None
    if args.treatments:
        treatments = [t.strip() for t in args.treatments.split(",") if t.strip()]

    # Handle DAG export
    if is_dag_mode:
        if args.output == "dot":
            dot = run_dag_export()
            output_cli(dot)
        elif args.output == "svg":
            # Render DOT to SVG
            svg_path = run_dag_to_svg(args.html_path)
            if not args.quiet:
                print(f"SVG saved to: {svg_path}")
        else:
            # For non-dot/svg output, still export structure
            dag_builder = CausalDAGBuilder()
            dag_builder.build_from_yaml()
            info = dag_builder.summary()
            if args.output == "json":
                output_json(info)
            else:
                output_cli(f"DAG: {info['total_nodes']} nodes, {info['total_edges']} edges")
                output_cli(f"Valid: {info['is_valid']}")
                if info.get("validation_issues"):
                    for issue in info["validation_issues"]:
                        output_cli(f"  - {issue}")
        return 0

    # Handle EWMA mode
    if is_ewma:
        result = run_ewma(
            dept_id=args.dept,
            indicator=args.indicator,
            lambda_param=args.lambda_param,
        )
        if args.output == "cli":
            # Wrap in a dict for generate_ewma_report
            ewma_result = {
                "ewma_values": result["ewma_values"],
                "ucl": result["ucl"],
                "lcl": result["lcl"],
                "current_value": result["current_ewma"],
                "drift_points": [
                    {"index": i, **dp}
                    for i, dp in enumerate(result["drift_points"])
                ],
            }
            report = generate_ewma_report(
                ewma_result,
                indicator_name=args.indicator,
                dept_name=args.dept,
            )
            output_cli(report)
        elif args.output == "html":
            loader = UnifiedDataLoader()
            data = loader.align_by_dept_month()
            ewma_results = {args.dept: type("obj", (), result)()}
            path = generate_html_report(
                output_path=args.html_path,
                dag_builder=CausalDAGBuilder(),
                attribution_result=None,
                ewma_results=None,
                sensitivity_result=None,
                title="EWMA控制图报告",
                subtitle=f"科室: {args.dept}",
                default_dept=args.dept,
            )
            output_html(args.html_path, open(path).read())
        else:
            output_json(result)
        return 0

    # Handle attribution mode
    if is_attribution:
        result = run_attribution(
            outcome=args.outcome,
            method=args.method,
            dept_id=args.dept,
            treatments=treatments,
        )

        if args.output == "cli":
            report = generate_attribution_report(
                result,
                title="因果归因分析报告",
                subtitle=f"科室: {args.dept} | 结果: {args.outcome}",
                show_paths=False,
            )
            output_cli(report)
        elif args.output == "html":
            path = generate_full_html_report(
                output_path=args.html_path,
                outcome=args.outcome,
                method=args.method,
                dept_id=args.dept,
            )
            if not args.quiet:
                print(f"HTML report saved to: {path}")
        else:  # json
            output_json(result)
        return 0

    # Handle counterfactual mode (single treatment)
    if is_counterfactual:
        if not args.treatment or not args.outcome:
            print("Error: --counterfactual requires --treatment and --outcome", file=sys.stderr)
            return 1

        result = run_counterfactual(
            treatment=args.treatment,
            value=args.value,
            outcome=args.outcome,
            dept_id=args.dept,
            output_format=args.output,
        )

        if args.output == "cli":
            from reports.counterfactual_reporter import generate_counterfactual_summary
            summary = generate_counterfactual_summary(
                result,
                outcome=args.outcome,
            )
            output_cli(summary)
        else:
            output_json(result)
        return 0

    # Handle enumerate mode
    if is_enumerate:
        if not args.outcome:
            print("Error: --enumerate requires --outcome", file=sys.stderr)
            return 1

        results = run_counterfactual_enumerate(
            outcome=args.outcome,
            treatments=treatments,
            dept_id=args.dept,
            top_k=args.top_k,
        )

        if args.output == "cli":
            report = generate_counterfactual_report(
                results,
                outcome=args.outcome,
                title="反事实推断分析报告",
                subtitle=f"科室: {args.dept}",
            )
            output_cli(report)
        else:
            output_json({
                "outcome": args.outcome,
                "results": results,
                "timestamp": datetime.now().isoformat(),
            })
        return 0

    # Handle sensitivity mode
    if is_sensitivity:
        if not args.outcome:
            print("Error: --sensitivity requires --outcome", file=sys.stderr)
            return 1

        result = run_sensitivity(
            outcome=args.outcome,
            method=args.method,
            dept_id=args.dept,
        )

        if args.output == "cli":
            # Format the sensitivity result dict as text (no re-analysis needed)
            lines = [
                "=== 敏感性分析报告 ===",
                f"结果变量: {result.get('outcome_label', result.get('outcome', 'unknown'))}",
                f"分析方法: {result.get('method', 'unknown')}",
                "",
                "【总体评估】",
                result.get("summary", ""),
                "",
                f"{'变量':<25} {'原始效应':>10} {'E-value':>8} {'结论':>15}",
                "-" * 60,
            ]
            for t in result.get("treatments", []):
                conclusion_map = {
                    "robust": "稳健",
                    "moderate_sensitivity": "中等敏感",
                    "high_sensitivity": "高度敏感",
                }
                conclusion_str = conclusion_map.get(t.get("conclusion", ""), t.get("conclusion", ""))
                lines.append(
                    f"{t.get('treatment_label', t.get('treatment', '')):<25} "
                    f"{t.get('original_effect', 0):>10.4f} "
                    f"{t.get('e_value', 0):>8.3f} "
                    f"{conclusion_str:>15}"
                )
            output_cli("\n".join(lines))
        else:
            output_json(result)
        return 0

    # No mode selected — show help
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
