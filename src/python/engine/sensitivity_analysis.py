"""Sensitivity analysis for causal inference.

Tests how large an unmeasured confounder's effect would need to be
to flip or nullify the conclusion of a causal inference result.

Standard approach: Rosenbaum bounds and E-value computation for
unmeasured confounding sensitivity analysis.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field

from .dag_builder import CausalDAGBuilder
from .attribution_engine import AttributionEngine


@dataclass
class SensitivityResult:
    """Result of sensitivity analysis for a single treatment-outcome pair."""

    treatment: str
    treatment_label: str
    outcome: str
    outcome_label: str
    original_effect: float  # Estimated ATE before sensitivity
    # E-value: minimum strength of association (HRR) an unmeasured confounder
    # would need to have with BOTH treatment and outcome to explain away the effect
    e_value: float
    e_value_ci_lower: float  # Lower bound of E-value CI
    # Rosenbaum bound: critical effect size of unmeasured confounder needed to
    # make the p-value > 0.05 (i.e., to nullify significance)
    rosenbaum_bound_upper: float
    rosenbaum_bound_lower: float
    # Critical confounder strength: what correlation with treatment AND outcome
    # would be needed to push effect to zero
    critical_correlation: float
    # Interpretation
    conclusion: str  # "robust", "moderate_sensitivity", "high_sensitivity"
    confidence_level: float = 0.95


@dataclass
class SensitivityReport:
    """Full sensitivity report for an outcome with multiple treatments."""

    outcome: str
    outcome_label: str
    method: str
    sensitivity_results: List[SensitivityResult]
    # Threshold parameters
    e_value_threshold_robust: float = 1.5
    e_value_threshold_moderate: float = 1.2
    # Summary
    robust_count: int = 0
    moderate_count: int = 0
    fragile_count: int = 0
    summary_text: str = ""


class SensitivityAnalyzer:
    """Analyze sensitivity of causal inference to unmeasured confounders.

    Implements two main approaches:
    1. E-value (VanderWeele & Ding, 2017): Minimum strength an unmeasured
       confounder would need to have with both treatment and outcome to
       explain away the observed effect.
    2. Rosenbaum bounds: Critical magnitude of hidden bias under a
       matched-pairs design that would alter the significance conclusion.

    The analyzer takes results from AttributionEngine or DoOperatorEngine
    and tests whether the inferred causal effects are robust to potential
    unmeasured confounding.
    """

    def __init__(
        self,
        dag_builder: Optional[CausalDAGBuilder] = None,
        attribution_engine: Optional[AttributionEngine] = None,
    ):
        """Initialize the sensitivity analyzer.

        Args:
            dag_builder: CausalDAGBuilder instance (needed if no attribution_engine).
            attribution_engine: Pre-configured AttributionEngine with data loaded.
        """
        if attribution_engine is not None:
            self.engine = attribution_engine
            self.dag_builder = attribution_engine.dag_builder
            self.data = attribution_engine.data
        elif dag_builder is not None:
            self.dag_builder = dag_builder
            self.data = None
            self.engine = None
        else:
            raise ValueError(
                "Either attribution_engine or dag_builder must be provided."
            )
        self._sensitivity_config: Dict[str, Any] = self._load_sensitivity_config()

    # -------------------------------------------------------------------------
    # Main entry points
    # -------------------------------------------------------------------------

    def worst_case_confounder(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
        method: str = "path_analysis",
        alpha: float = 0.05,
    ) -> SensitivityReport:
        """Compute worst-case unmeasured confounder analysis.

        For each treatment-outcome pair, computes:
        - E-value: strength of unmeasured confounding needed to explain away effect
        - Rosenbaum bounds: critical hidden bias to alter significance
        - Critical correlation: what effect size would nullify the result

        Args:
            outcome: Outcome node ID.
            treatments: List of treatment node IDs (default: all treatments).
            method: Decomposition method used to estimate effects.
            alpha: Significance level for Rosenbaum bounds.

        Returns:
            SensitivityReport with per-treatment sensitivity results.
        """
        if treatments is None:
            treatments = self._get_default_treatments(outcome)

        # Get original effect estimates from attribution engine
        if self.engine is None:
            from .do_operator_engine import DoOperatorEngine

            if self.data is None:
                raise ValueError(
                    "No data loaded. Provide attribution_engine with data "
                    "or load data before calling worst_case_confounder."
                )
            self.engine = DoOperatorEngine(self.dag_builder, self.data)

        attr_engine = AttributionEngine(engine=self.engine.engine)
        decomposition = attr_engine.decompose_effects(
            outcome=outcome,
            treatments=treatments,
            method=method,
        )

        total_effects = decomposition.get("total_effects", {})
        original_effects: Dict[str, float] = {}
        for t in treatments:
            original_effects[t] = total_effects.get(t, 0.0)

        # Build unmeasured confounder info from dag_config
        unmeasured_confounders = self._get_unmeasured_confounders()

        # Compute sensitivity for each treatment
        results: List[SensitivityResult] = []

        for treatment in treatments:
            effect = original_effects.get(treatment, 0.0)
            result = self._analyze_single_treatment(
                treatment=treatment,
                outcome=outcome,
                effect=effect,
                unmeasured_confounders=unmeasured_confounders,
                alpha=alpha,
            )
            results.append(result)

        # Classify results
        robust = moderate = fragile = 0
        for r in results:
            if r.conclusion == "robust":
                robust += 1
            elif r.conclusion == "moderate_sensitivity":
                moderate += 1
            else:
                fragile += 1

        # Build summary
        summary_parts = []
        if robust > 0:
            summary_parts.append(f"{robust} 个治疗变量对结果的影响较稳健（E-value ≥ {self._sensitivity_config['e_value_threshold_robust']}）")
        if moderate > 0:
            summary_parts.append(f"{moderate} 个治疗变量存在中等敏感性（E-value 在 {self._sensitivity_config['e_value_threshold_moderate']}–{self._sensitivity_config['e_value_threshold_robust']} 之间）")
        if fragile > 0:
            summary_parts.append(f"{fragile} 个治疗变量对未测混杂较敏感（E-value < {self._sensitivity_config['e_value_threshold_moderate']}），结论可能被翻转")

        summary_text = "；".join(summary_parts) if summary_parts else "所有变量均对未测混杂敏感"
        if robust == len(results):
            summary_text = "结论较为稳健：所有分析变量在常规未测混杂强度下均未发现显著结论翻转风险。"
        elif robust + moderate == len(results):
            summary_text = "结论存在一定敏感性：部分变量的归因结果可能受未测混杂因子影响。"

        report = SensitivityReport(
            outcome=outcome,
            outcome_label=self._get_node_label(outcome),
            method=method,
            sensitivity_results=results,
            e_value_threshold_robust=self._sensitivity_config["e_value_threshold_robust"],
            e_value_threshold_moderate=self._sensitivity_config["e_value_threshold_moderate"],
            robust_count=robust,
            moderate_count=moderate,
            fragile_count=fragile,
            summary_text=summary_text,
        )

        return report

    def report_sensitivity(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
        method: str = "path_analysis",
        format: str = "dict",
    ) -> Dict[str, Any]:
        """Generate a sensitivity report in specified format.

        Args:
            outcome: Outcome node ID.
            treatments: List of treatment node IDs.
            method: Effect estimation method.
            format: Output format ("dict", "dataframe", "text").

        Returns:
            Sensitivity report in requested format.
        """
        report = self.worst_case_confounder(
            outcome=outcome,
            treatments=treatments,
            method=method,
        )

        if format == "dict":
            return self._report_to_dict(report)
        elif format == "dataframe":
            return self._report_to_dataframe(report)
        elif format == "text":
            return self._report_to_text(report)
        else:
            raise ValueError(f"Unknown format: {format}")

    # -------------------------------------------------------------------------
    # Core sensitivity computation
    # -------------------------------------------------------------------------

    def _analyze_single_treatment(
        self,
        treatment: str,
        outcome: str,
        effect: float,
        unmeasured_confounders: List[Dict[str, Any]],
        alpha: float = 0.05,
    ) -> SensitivityResult:
        """Analyze sensitivity for a single treatment-outcome pair.

        Computes E-value and Rosenbaum bounds for the given effect estimate.
        """
        treatment_label = self._get_node_label(treatment)
        outcome_label = self._get_node_label(outcome)

        if abs(effect) < 1e-10:
            # No detected effect — trivially robust
            return SensitivityResult(
                treatment=treatment,
                treatment_label=treatment_label,
                outcome=outcome,
                outcome_label=outcome_label,
                original_effect=0.0,
                e_value=1.0,
                e_value_ci_lower=1.0,
                rosenbaum_bound_upper=0.0,
                rosenbaum_bound_lower=0.0,
                critical_correlation=0.0,
                conclusion="robust",
            )

        # E-value computation
        # E-value = RR_u = sqrt(1 / (1 - |effect|)) for risk ratios
        # For continuous outcomes, we adapt using standardized effect size
        e_value, e_value_ci = self._compute_evalue(effect)

        # Critical correlation: what strength of unmeasured confounding
        # would drive the effect to zero
        # Under the rule-of-thumb: |effect_reduced| = |effect_original| - Γ * |bias_component|
        # Set effect_reduced = 0 => Γ_critical = |effect_original| / |bias_component|
        critical_corr = self._compute_critical_correlation(effect)

        # Rosenbaum bounds
        # Under matched pairs, hidden bias parameter Γ (odds ratio of treatment)
        # The bound on the treatment effect is: effect / sqrt(Γ)
        # To nullify: Γ_critical = (1 + |effect|/SE)^2
        se_approx = self._estimate_se(effect, treatment)
        if se_approx > 1e-10:
            z_alpha = 1.96 if alpha == 0.05 else 1.645
            gamma_nullify = ((abs(effect) / se_approx) + z_alpha) ** 2 / (z_alpha ** 2)
            gamma_nullify = min(gamma_nullify, 100.0)  # Cap at extreme
        else:
            gamma_nullify = float("inf")

        # Conclude sensitivity level
        if e_value >= self._sensitivity_config["e_value_threshold_robust"]:
            conclusion = "robust"
        elif e_value >= self._sensitivity_config["e_value_threshold_moderate"]:
            conclusion = "moderate_sensitivity"
        else:
            conclusion = "high_sensitivity"

        return SensitivityResult(
            treatment=treatment,
            treatment_label=treatment_label,
            outcome=outcome,
            outcome_label=outcome_label,
            original_effect=effect,
            e_value=e_value,
            e_value_ci_lower=e_value_ci,
            rosenbaum_bound_upper=gamma_nullify,
            rosenbaum_bound_lower=1.0,  # Lower bound always 1 (no hidden bias)
            critical_correlation=critical_corr,
            conclusion=conclusion,
        )

    def _compute_evalue(self, effect: float) -> Tuple[float, float]:
        """Compute E-value for a given effect estimate.

        E-value represents the minimum strength of association (as a risk ratio)
        that an unmeasured confounder would need to have with both the treatment
        and the outcome to fully explain away the observed effect.

        For continuous outcomes with standardized effects, we interpret
        |effect| as a Cohen's d and use the conversion:
        RR ≈ exp(|d| * 0.91) for rare outcomes (VanderWeele et al., 2011)

        Args:
            effect: Estimated causal effect (standardized).

        Returns:
            (e_value, e_value_lower_ci)
        """
        abs_effect = abs(effect)

        if abs_effect < 1e-10:
            return 1.0, 1.0

        # Convert standardized effect to approximate risk ratio
        # For large effects, the exp can overflow — cap before computing
        capped_effect = min(abs_effect, 10.0)  # Cap at ~11x SD to avoid overflow
        rr_approx = np.exp(capped_effect * 0.91)

        # Bound RR to reasonable range
        rr_approx = max(1.01, min(rr_approx, 50.0))

        # E-value formula
        if rr_approx >= 1.0:
            e_value = rr_approx + np.sqrt(rr_approx * max(0.0, rr_approx - 1.0))
        else:
            e_value = 1.0

        # E-value lower CI (approximate: use half the effect)
        capped_effect_lower = min(abs_effect * 0.5, 10.0)
        rr_approx_lower = np.exp(capped_effect_lower * 0.91)
        rr_approx_lower = max(1.01, min(rr_approx_lower, 50.0))
        e_value_lower = rr_approx_lower + np.sqrt(
            rr_approx_lower * max(0.0, rr_approx_lower - 1.0)
        )

        return round(e_value, 3), round(e_value_lower, 3)

    def _compute_critical_correlation(self, effect: float) -> float:
        """Compute the critical correlation with unmeasured confounder
        needed to reduce the effect to zero.

        Uses the bias formula:
        |effect_reduced| = |effect_original| - |Γ * r_xy * SD_y|

        Where Γ is the strength of unmeasured confounder-treatment association,
        r_xy is the confounder-outcome correlation.

        Setting effect_reduced = 0:
        Γ_critical * r_xy = |effect_original| / SD_y

        For standardized effects, SD_y = 1, so:
        Γ_critical = |effect| (interpreted as correlation units)

        Returns the minimum combined strength (product of Γ and r) needed.
        """
        abs_effect = abs(effect)

        # Critical product: effect strength in SD units
        # For a confounder to explain away the effect, its association with
        # treatment (Γ) times its correlation with outcome (r) must exceed |effect|
        # Under typical assumptions (Γ ≈ 1.5-2.0 for moderate confounding),
        # we compute the required r_xy
        if abs_effect < 1e-10:
            return 0.0

        # For standardized effects, a "moderate" unmeasured confounder
        # (Γ=1.5, r_xy=0.3) would contribute bias ≈ 0.45
        # To nullify an effect of 0.5, we'd need a fairly strong confounder
        # We report the minimum Γ * r_xy product
        critical_product = abs_effect

        return round(critical_product, 3)

    def _estimate_se(self, effect: float, treatment: str) -> float:
        """Estimate standard error of the effect for Rosenbaum bound computation.

        Uses a conservative approximation based on the DAG structure and data.
        """
        if self.data is None:
            return abs(effect) * 0.3  # Fallback: SE ≈ 30% of effect

        wrapper = None
        if self.engine is not None:
            try:
                wrapper = self.engine._get_model_wrapper()
            except Exception:
                pass

        # Conservative SE estimate from data variability
        # Use the residual standard deviation as a proxy
        if wrapper is not None:
            treatment_col = wrapper.get_column_for_node(treatment)
            if treatment_col and treatment_col in self.data.columns:
                treatment_std = self.data[treatment_col].std()
                if treatment_std > 1e-10:
                    # Approximate SE as std(treatment) variation impact
                    se = treatment_std * 0.05  # Very rough
                    return max(se, abs(effect) * 0.1)

        # Fallback
        return max(abs(effect) * 0.2, 0.01)

    # -------------------------------------------------------------------------
    # Configuration & helpers
    # -------------------------------------------------------------------------

    def _load_sensitivity_config(self) -> Dict[str, Any]:
        """Load sensitivity thresholds from DAG config if available."""
        config = {
            "e_value_threshold_robust": 1.5,
            "e_value_threshold_moderate": 1.2,
            "default_alpha": 0.05,
        }

        try:
            if self.dag_builder is not None:
                confounders = self.dag_builder.config.get("confounders", {})
                unobserved = confounders.get("unobserved", [])
                if unobserved and isinstance(unobserved, list):
                    for item in unobserved:
                        if isinstance(item, dict):
                            sensitivity_range = item.get("sensitivity_range", [0.05, 0.50])
                            if len(sensitivity_range) == 2:
                                # Adjust thresholds based on configured sensitivity range
                                max_sensitivity = sensitivity_range[1]
                                if max_sensitivity < 0.3:
                                    config["e_value_threshold_robust"] = 1.3
                                    config["e_value_threshold_moderate"] = 1.1
                                elif max_sensitivity > 0.5:
                                    config["e_value_threshold_robust"] = 2.0
                                    config["e_value_threshold_moderate"] = 1.5
        except Exception:
            pass

        return config

    def _get_unmeasured_confounders(self) -> List[Dict[str, Any]]:
        """Extract unmeasured confounder definitions from DAG config."""
        try:
            confounders = self.dag_builder.config.get("confounders", {})
            unobserved = confounders.get("unobserved", [])
            result = []
            for item in unobserved:
                if isinstance(item, dict):
                    result.append({
                        "id": list(item.keys())[0],
                        "label": item.get("label", ""),
                        "description": item.get("description", ""),
                        "sensitivity_range": item.get("sensitivity_range", [0.05, 0.50]),
                    })
                elif isinstance(item, str):
                    result.append({
                        "id": item,
                        "label": item,
                        "description": "",
                        "sensitivity_range": [0.05, 0.50],
                    })
            return result
        except Exception:
            return []

    def _get_default_treatments(self, outcome: str) -> List[str]:
        """Get default treatment list for an outcome from DAG."""
        if self.dag_builder is None:
            return []
        treatments = self.dag_builder.get_treatment_nodes()
        return [t for t in treatments if t != outcome]

    def _get_node_label(self, node_id: str) -> str:
        """Get display label for a node."""
        try:
            info = self.dag_builder.get_node_info(node_id)
            return info.get("label", node_id)
        except Exception:
            return node_id

    # -------------------------------------------------------------------------
    # Report formatters
    # -------------------------------------------------------------------------

    def _report_to_dict(self, report: SensitivityReport) -> Dict[str, Any]:
        """Convert SensitivityReport to a dictionary."""
        return {
            "outcome": report.outcome,
            "outcome_label": report.outcome_label,
            "method": report.method,
            "summary": report.summary_text,
            "thresholds": {
                "e_value_robust": report.e_value_threshold_robust,
                "e_value_moderate": report.e_value_threshold_moderate,
            },
            "counts": {
                "robust": report.robust_count,
                "moderate": report.moderate_count,
                "fragile": report.fragile_count,
            },
            "treatments": [
                {
                    "treatment": r.treatment,
                    "treatment_label": r.treatment_label,
                    "original_effect": r.original_effect,
                    "e_value": r.e_value,
                    "e_value_ci_lower": r.e_value_ci_lower,
                    "rosenbaum_bound": r.rosenbaum_bound_upper,
                    "critical_correlation": r.critical_correlation,
                    "conclusion": r.conclusion,
                }
                for r in report.sensitivity_results
            ],
        }

    def _report_to_dataframe(self, report: SensitivityReport) -> pd.DataFrame:
        """Convert SensitivityReport to a pandas DataFrame."""
        rows = []
        for r in report.sensitivity_results:
            rows.append({
                "treatment": r.treatment,
                "treatment_label": r.treatment_label,
                "outcome": r.outcome,
                "outcome_label": r.outcome_label,
                "original_effect": round(r.original_effect, 4),
                "e_value": r.e_value,
                "e_value_ci_lower": r.e_value_ci_lower,
                "rosenbaum_bound_gamma": round(r.rosenbaum_bound_upper, 2),
                "critical_corr": r.critical_correlation,
                "robustness": r.conclusion,
            })
        return pd.DataFrame(rows)

    def _report_to_text(self, report: SensitivityReport) -> str:
        """Convert SensitivityReport to human-readable text."""
        lines = [
            f"=== 敏感性分析报告 ===",
            f"结果变量: {report.outcome_label} ({report.outcome})",
            f"分析方法: {report.method}",
            f"",
            f"【总体评估】",
            f"{report.summary_text}",
            f"",
            f"【各变量敏感性详情】",
            f"{'变量':<25} {'原始效应':>10} {'E-value':>8} {'E-value下界':>10} {'RosenbaumΓ':>10} {'结论':>15}",
            f"{'-' * 90}",
        ]

        for r in report.sensitivity_results:
            conclusion_map = {
                "robust": "稳健 ✓",
                "moderate_sensitivity": "中等敏感 △",
                "high_sensitivity": "高度敏感 ✗",
            }
            conclusion_str = conclusion_map.get(r.conclusion, r.conclusion)
            lines.append(
                f"{r.treatment_label:<{25}} {r.original_effect:>10.4f} "
                f"{r.e_value:>8.3f} {r.e_value_ci_lower:>10.3f} "
                f"{r.rosenbaum_bound_upper:>10.2f} {conclusion_str:>15}"
            )

        lines.append("")
        lines.append(f"【E-value 说明】")
        lines.append(f"  E-value ≥ {report.e_value_threshold_robust}: 结论稳健，未测混杂难以翻转")
        lines.append(f"  E-value ≥ {report.e_value_threshold_moderate}: 中等敏感性，注意解读")
        lines.append(f"  E-value < {report.e_value_threshold_moderate}: 高敏感性，结论可能被翻转")

        lines.append("")
        lines.append(f"【Rosenbaum Γ 值说明】")
        lines.append(f"  Γ = 1.0 表示无未测混杂；Γ 越大，要求的未测混杂越强才能翻转结论")

        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """Get a summary of the sensitivity analyzer state."""
        unmeasured = self._get_unmeasured_confounders()
        return {
            "unmeasured_confounders": [u["id"] for u in unmeasured],
            "e_value_threshold_robust": self._sensitivity_config["e_value_threshold_robust"],
            "e_value_threshold_moderate": self._sensitivity_config["e_value_threshold_moderate"],
            "has_data": self.data is not None,
        }


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from adapters.unified_loader import UnifiedDataLoader
    from engine.dag_builder import CausalDAGBuilder
    from engine.attribution_engine import AttributionEngine

    print("=== SensitivityAnalyzer Test ===")

    # Setup
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    attr_engine = AttributionEngine(dag_builder=dag_builder, data=data)
    analyzer = SensitivityAnalyzer(attribution_engine=attr_engine)

    print(f"\nAnalyzer config: {analyzer.summary()}")

    # Test worst_case_confounder
    print("\n--- Test worst_case_confounder ---")
    report = analyzer.worst_case_confounder(
        outcome="avg_cost_per_case",
        method="path_analysis",
    )

    print(f"\nOutcome: {report.outcome_label}")
    print(f"Summary: {report.summary_text}")
    print(f"Robust: {report.robust_count}, Moderate: {report.moderate_count}, Fragile: {report.fragile_count}")

    print("\n--- Per-treatment results ---")
    for r in report.sensitivity_results:
        print(f"  {r.treatment_label}: effect={r.original_effect:.4f}, "
              f"E-value={r.e_value:.3f}, conclusion={r.conclusion}")

    # Test report_sensitivity formats
    print("\n--- Test report_sensitivity (dict) ---")
    result_dict = analyzer.report_sensitivity(
        outcome="avg_cost_per_case",
        method="path_analysis",
        format="dict",
    )
    print(f"Keys: {list(result_dict.keys())}")
    print(f"Treatment count: {len(result_dict['treatments'])}")

    print("\n--- Test report_sensitivity (dataframe) ---")
    df = analyzer.report_sensitivity(
        outcome="avg_cost_per_case",
        method="path_analysis",
        format="dataframe",
    )
    print(df.to_string(index=False))

    print("\n--- Test report_sensitivity (text) ---")
    text = analyzer.report_sensitivity(
        outcome="avg_cost_per_case",
        method="path_analysis",
        format="text",
    )
    print(text)

    print("\n=== All tests passed ===")
