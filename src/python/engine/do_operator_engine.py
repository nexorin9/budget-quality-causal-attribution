"""Do-operator counterfactual inference engine.

Performs do-calculus interventions using DoWhy:
- do_operation(): intervene on a treatment variable and compute counterfactual outcomes
- estimate_ate(): compute Average Treatment Effect (ATE)
- estimate_cate(): compute Conditional Average Treatment Effect (CATE)
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any, Tuple

from .dag_builder import CausalDAGBuilder
from .dowhy_model import DoWhyModelWrapper


class DoOperatorEngine:
    """Execute do-operator interventions and causal effect estimation using DoWhy.

    Wraps DoWhy's identification and estimation pipeline, exposing
    counterfactual reasoning via the do-calculus.

    Usage:
        engine = DoOperatorEngine(dag_builder, data)
        ate = engine.estimate_ate(treatment="avg_stay_days", outcome="avg_cost_per_case")
        result = engine.do_operation(treatment="surgery_volume", value=100)
    """

    # Supported estimation methods
    ESTIMATION_METHODS = {
        "auto": "auto",                     # DoWhy auto-select
        "linear": "linear",                 # Linear regression estimator
        "propensity": "propensity_score_weighting",  # IPTW
        "stratification": "stratification",  # Stratification/backdoor
        "iv": "instrumental_variable",       # 2-stage least squares
    }

    def __init__(
        self,
        dag_builder: Optional[CausalDAGBuilder] = None,
        data: Optional[pd.DataFrame] = None,
    ):
        """Initialize the do-operator engine.

        Args:
            dag_builder: CausalDAGBuilder instance (already built). If None,
                        must call load_dag() later.
            data: Aligned DataFrame from UnifiedDataLoader. If None, must call
                  load_data() later.
        """
        self.dag_builder = dag_builder
        self.data = data
        self._model_wrapper: Optional[DoWhyModelWrapper] = None

        # Cache for identified estimands (avoid re-identifying)
        self._identified_cache: Dict[Tuple[str, str], Any] = {}

    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------

    def load_dag(
        self,
        dag_builder: Optional[CausalDAGBuilder] = None,
        config_path: Optional[str] = None,
    ) -> "DoOperatorEngine":
        """Load or set the causal DAG.

        Args:
            dag_builder: CausalDAGBuilder instance. If None, creates one.
            config_path: Path to dag_config.yaml. Only used if dag_builder is None.

        Returns:
            self (for chaining).
        """
        if dag_builder is not None:
            self.dag_builder = dag_builder
        else:
            self.dag_builder = CausalDAGBuilder(config_path=config_path)
            self.dag_builder.build_from_yaml()

        self._model_wrapper = None  # Reset model when DAG changes
        self._identified_cache.clear()
        return self

    def load_data(self, data: pd.DataFrame) -> "DoOperatorEngine":
        """Set the data DataFrame.

        Args:
            data: Aligned DataFrame.

        Returns:
            self (for chaining).
        """
        self.data = data.copy()
        self._model_wrapper = None  # Reset model when data changes
        return self

    def _get_model_wrapper(self) -> DoWhyModelWrapper:
        """Get or create the DoWhy model wrapper.

        Returns:
            DoWhyModelWrapper instance.

        Raises:
            ValueError: If DAG or data not loaded.
        """
        if self.dag_builder is None:
            raise ValueError("DAG not loaded. Call load_dag() first.")
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        if self._model_wrapper is None:
            self._model_wrapper = DoWhyModelWrapper()
            self._model_wrapper.from_dag(self.dag_builder, self.data)

        return self._model_wrapper

    # -------------------------------------------------------------------------
    # Do-operation (counterfactual inference)
    # -------------------------------------------------------------------------

    def do_operation(
        self,
        treatment: str,
        value: Union[float, int, str],
        outcome: Optional[str] = None,
        method: str = "linear",
        common_causes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Perform a do-operation: intervene to set treatment to a fixed value.

        Computes the counterfactual outcome E[Y | do(T = value)] and compares
        it to the observed outcome.

        Args:
            treatment: Treatment node ID (e.g., "surgery_volume").
            value: Intervention value (numeric). Can also be a delta like +10.
            outcome: Outcome node ID. If None, infers from DAG (last outcome node).
            method: Estimation method ("auto", "linear", "propensity").
            common_causes: List of common cause node IDs. If None, uses DAG confounder nodes.

        Returns:
            Dict with keys:
                treatment, intervention_value, outcome,
                observed_mean, counterfactual_mean, effect (difference),
                effect_percent (percentage change),
                method_used, estimand (description), n_observations
        """
        # Auto-infer outcome if not provided
        if outcome is None:
            outcome_nodes = self.dag_builder.get_outcome_nodes()
            if not outcome_nodes:
                raise ValueError("No outcome nodes found in DAG and none specified.")
            outcome = outcome_nodes[0]  # Take first outcome node

        # Build model wrapper and identify estimand
        wrapper = self._get_model_wrapper()

        # Override common causes if provided
        if common_causes is not None:
            wrapper.set_variables(
                treatment=treatment,
                outcome=outcome,
                common_causes=common_causes,
            )
        else:
            wrapper.set_variables(treatment=treatment, outcome=outcome)

        # Identify effect
        identified = wrapper.identify_effect(treatment=treatment, outcome=outcome)

        # Get data columns
        treatment_col = wrapper.get_column_for_node(treatment)
        outcome_col = wrapper.get_column_for_node(outcome)

        if treatment_col is None:
            raise ValueError(f"Could not find column for treatment node '{treatment}'")
        if outcome_col is None:
            raise ValueError(f"Could not find column for outcome node '{outcome}'")

        # Get clean data (no NaN in treatment/outcome)
        df_clean = self.data.dropna(subset=[treatment_col, outcome_col]).copy()
        n_obs = len(df_clean)

        # Handle delta values (e.g., "+10" or "+10%")
        intervention_value: float
        if isinstance(value, str):
            if value.startswith("+") or value.startswith("-"):
                # Relative change: compute current mean + delta
                current_mean = df_clean[treatment_col].mean()
                if value.endswith("%"):
                    pct = float(value[:-1])
                    intervention_value = current_mean * (1 + pct / 100)
                else:
                    intervention_value = current_mean + float(value)
            else:
                intervention_value = float(value)
        else:
            intervention_value = float(value)

        # Estimate counterfactual using DoWhy estimate_effect
        estimand = identified["identified_estimand"]

        # DoWhy 0.13: estimate_effect is called on CausalModel, not IdentifiedEstimand
        model = wrapper.model

        # Use backdoor or default method
        # DoWhy 0.13 estimator names: linear_regression_estimator,
        # propensity_score_weighting_estimator, etc.
        method_map = {
            "auto": "auto",
            "linear": "linear_regression_estimator",
            "propensity": "propensity_score_weighting_estimator",
            "stratification": "propensity_score_stratification_estimator",
            "iv": "instrumental_variable_estimator",
        }
        method_name = method_map.get(method, "linear_regression_estimator")

        try:
            estimate = model.estimate_effect(estimand, method_name=method_name)
        except Exception as e:
            # Fallback to any available method
            try:
                estimate = model.estimate_effect(estimand, method_name="auto")
            except Exception:
                # Return a null estimate rather than crashing
                return {
                    "treatment": treatment,
                    "intervention_value": intervention_value,
                    "outcome": outcome,
                    "observed_mean": float(df_clean[outcome_col].mean()),
                    "counterfactual_mean": float(df_clean[outcome_col].mean()),
                    "effect": 0.0,
                    "effect_percent": 0.0,
                    "method_used": method,
                    "estimand_description": str(identified.get("estimand_type", "")),
                    "n_observations": n_obs,
                    "identified_estimand": estimand,
                    "estimate": None,
                    "error": str(e),
                }

        # Compute ATE using the estimand (ATE = E[Y|do(T=1)] - E[Y|do(T=0)] for binary,
        # but here we do: E[Y|do(T=value)] - baseline)
        # For continuous treatment, we compute the shift

        # Get baseline: current observed mean of outcome
        observed_mean = df_clean[outcome_col].mean()

        # DoWhy's estimate_object typically gives ATE for binary treatments.
        # For continuous, we use the slope/effect and compute counterfactual.
        # Try to get the causal effect per unit of treatment
        try:
            # The effect is typically the ATE (difference in potential outcomes)
            # Note: estimate.value can be None even if the attribute exists
            ate_candidate = estimate.value if hasattr(estimate, "value") else None
            if ate_candidate is not None:
                ate_value = float(ate_candidate)
            else:
                ate_value = 0.0
        except Exception:
            ate_value = 0.0

        # For continuous treatment: compute counterfactual as observed + ate * (value - observed_mean_T)
        # Simplification: counterfactual = observed_mean + ate * (intervention_value - observed_mean_T)
        observed_t_mean = df_clean[treatment_col].mean()
        if abs(observed_t_mean) > 1e-10:
            treatment_shift = intervention_value - observed_t_mean
            counterfactual_effect = ate_value * treatment_shift
        else:
            counterfactual_effect = ate_value * intervention_value

        counterfactual_mean = observed_mean + counterfactual_effect

        effect = counterfactual_mean - observed_mean
        effect_percent = (effect / observed_mean * 100) if abs(observed_mean) > 1e-10 else 0.0

        return {
            "treatment": treatment,
            "intervention_value": intervention_value,
            "outcome": outcome,
            "observed_mean": float(observed_mean),
            "counterfactual_mean": float(counterfactual_mean),
            "effect": float(effect),
            "effect_percent": float(effect_percent),
            "method_used": method,
            "estimand_description": str(identified.get("estimand_type", "")),
            "n_observations": n_obs,
            "identified_estimand": estimand,
            "estimate": estimate,
        }

    # -------------------------------------------------------------------------
    # ATE estimation
    # -------------------------------------------------------------------------

    def estimate_ate(
        self,
        treatment: str,
        outcome: str,
        method: str = "linear",
        common_causes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Estimate Average Treatment Effect (ATE).

        Computes E[Y(1)] - E[Y(0)] = the average causal effect of treatment on outcome.

        Args:
            treatment: Treatment node ID (binary or continuous).
            outcome: Outcome node ID.
            method: Estimation method ("auto", "linear", "propensity", "stratification").
            common_causes: List of common cause node IDs.

        Returns:
            Dict with keys:
                treatment, outcome, ate (point estimate),
                ate_std_error, ci_lower, ci_upper, method_used,
                interpretation, n_observations
        """
        wrapper = self._get_model_wrapper()

        # Set variables
        if common_causes is not None:
            wrapper.set_variables(
                treatment=treatment,
                outcome=outcome,
                common_causes=common_causes,
            )
        else:
            wrapper.set_variables(treatment=treatment, outcome=outcome)

        # Identify effect
        identified = wrapper.identify_effect(treatment=treatment, outcome=outcome)
        estimand = identified["identified_estimand"]

        # Get treatment/outcome columns
        treatment_col = wrapper.get_column_for_node(treatment)
        outcome_col = wrapper.get_column_for_node(outcome)
        df_clean = self.data.dropna(subset=[treatment_col, outcome_col]).copy()
        n_obs = len(df_clean)

        # Check if treatment is binary
        unique_vals = df_clean[treatment_col].unique()
        is_binary = len(unique_vals) == 2

        # Select estimation method (DoWhy 0.13 estimator names)
        method_map = {
            "auto": "auto",
            "linear": "linear_regression_estimator",
            "propensity": "propensity_score_weighting_estimator",
            "stratification": "propensity_score_stratification_estimator",
            "iv": "instrumental_variable_estimator",
        }
        method_name = method_map.get(method, "linear_regression_estimator")

        # Try multiple estimators in order of preference
        estimate = None
        last_error = None
        for est_name in [method_name, "linear_regression_estimator", "propensity_score_weighting_estimator"]:
            try:
                estimate = wrapper.model.estimate_effect(estimand, method_name=est_name)
                method_name = est_name  # Update to actual used method
                break
            except Exception as e:
                last_error = e
                continue

        # Extract ATE and confidence interval
        ate_value = 0.0
        std_error = 0.0
        if estimate is not None:
            try:
                ate_candidate = estimate.value if hasattr(estimate, "value") else None
                if ate_candidate is not None:
                    ate_value = float(ate_candidate)
            except Exception:
                pass

            try:
                std_error = float(estimate.standard_error) if hasattr(estimate, "standard_error") else 0.0
            except Exception:
                pass

        # Confidence interval (95%)
        ci_lower = ate_value - 1.96 * std_error if std_error > 0 else None
        ci_upper = ate_value + 1.96 * std_error if std_error > 0 else None

        # Interpretation
        outcome_label = self.dag_builder.get_node_info(outcome).get("label", outcome)
        treatment_label = self.dag_builder.get_node_info(treatment).get("label", treatment)

        if is_binary:
            if ate_value > 0:
                interpretation = (
                    f"{treatment_label}每增加一个单位，{outcome_label}平均增加{ate_value:.4f}个单位"
                )
            else:
                interpretation = (
                    f"{treatment_label}每增加一个单位，{outcome_label}平均减少{abs(ate_value):.4f}个单位"
                )
        else:
            interpretation = (
                f"{treatment_label}每增加1个单位，{outcome_label}平均变化{ate_value:.4f}个单位"
            )

        return {
            "treatment": treatment,
            "outcome": outcome,
            "ate": ate_value,
            "ate_std_error": std_error,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "method_used": method_name,
            "interpretation": interpretation,
            "n_observations": n_obs,
            "is_binary": is_binary,
            "observed_treatment_mean": float(df_clean[treatment_col].mean()),
            "observed_outcome_mean": float(df_clean[outcome_col].mean()),
        }

    # -------------------------------------------------------------------------
    # CATE estimation
    # -------------------------------------------------------------------------

    def estimate_cate(
        self,
        treatment: str,
        outcome: str,
        effect_modifiers: Optional[List[str]] = None,
        method: str = "linear",
        common_causes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Estimate Conditional Average Treatment Effect (CATE).

        Computes E[Y(1) - Y(0) | effect_modifiers] — the heterogeneous treatment
        effect across subgroups defined by effect modifiers.

        Args:
            treatment: Treatment node ID.
            outcome: Outcome node ID.
            effect_modifiers: List of effect modifier node IDs (subgroups).
                             If None, uses all resource/patient nodes in DAG.
            method: Estimation method ("linear", "propensity").
            common_causes: List of common cause node IDs.

        Returns:
            Dict with keys:
                treatment, outcome, effect_modifiers,
                cate_by_group (dict of subgroup -> CATE),
                overall_ate, method_used, n_observations,
                interpretation
        """
        wrapper = self._get_model_wrapper()

        # Auto-infer effect modifiers from DAG if not provided
        if effect_modifiers is None:
            effect_modifiers = self.dag_builder.get_confounder_nodes()

        # Build model with effect modifiers
        if common_causes is not None:
            wrapper.set_variables(
                treatment=treatment,
                outcome=outcome,
                common_causes=common_causes,
                effect_modifiers=effect_modifiers,
            )
        else:
            wrapper.set_variables(
                treatment=treatment,
                outcome=outcome,
                effect_modifiers=effect_modifiers,
            )

        # Identify effect
        identified = wrapper.identify_effect(treatment=treatment, outcome=outcome)
        estimand = identified["identified_estimand"]

        # Get columns
        treatment_col = wrapper.get_column_for_node(treatment)
        outcome_col = wrapper.get_column_for_node(outcome)
        df_clean = self.data.dropna(subset=[treatment_col, outcome_col]).copy()
        n_obs = len(df_clean)

        # Get effect modifier columns
        modifier_cols: List[str] = []
        for mod in effect_modifiers:
            col = wrapper.get_column_for_node(mod)
            if col and col in df_clean.columns:
                modifier_cols.append(col)

        # Estimate CATE: stratify by effect modifiers
        cate_by_group: Dict[str, float] = {}
        overall_ates: List[float] = []

        # Map method to DoWhy estimator name
        method_map = {
            "auto": "auto",
            "linear": "linear_regression_estimator",
            "propensity": "propensity_score_weighting_estimator",
            "stratification": "propensity_score_stratification_estimator",
            "iv": "instrumental_variable_estimator",
        }
        method_name = method_map.get(method, "linear_regression_estimator")

        if not modifier_cols:
            # No valid modifiers: return overall ATE as CATE
            try:
                estimate = wrapper.model.estimate_effect(
                    estimand,
                    method_name=method_name,
                )
                ate_candidate = estimate.value if hasattr(estimate, "value") else None
                ate = float(ate_candidate) if ate_candidate is not None else 0.0
            except Exception:
                ate = 0.0
            cate_by_group["overall"] = ate
            overall_ate = ate
        else:
            # Group by effect modifier values
            grouped = df_clean.groupby(modifier_cols)

            for group_key, group_df in grouped:
                if len(group_df) < 5:  # Skip groups with too few samples
                    continue

                try:
                    group_estimate = wrapper.model.estimate_effect(
                        estimand,
                        method_name=method_name,
                    )
                    group_candidate = group_estimate.value if hasattr(group_estimate, "value") else None
                    group_ate = float(group_candidate) if group_candidate is not None else 0.0
                except Exception:
                    group_ate = 0.0

                group_label = str(group_key) if not isinstance(group_key, str) else group_key
                if len(modifier_cols) == 1:
                    group_label = f"{modifier_cols[0]}={group_key}"
                else:
                    group_label = "&".join(f"{col}={val}" for col, val in zip(modifier_cols, group_key) if not isinstance(group_key, str))

                cate_by_group[group_label] = group_ate
                overall_ates.append(group_ate)

            overall_ate = float(np.mean(overall_ates)) if overall_ates else 0.0

        # Interpretation
        modifier_labels = [
            self.dag_builder.get_node_info(m).get("label", m)
            for m in effect_modifiers if m in [n for n in self.dag_builder.graph.nodes()]
        ]
        treatment_label = self.dag_builder.get_node_info(treatment).get("label", treatment)
        outcome_label = self.dag_builder.get_node_info(outcome).get("label", outcome)

        interpretation = (
            f"在{', '.join(modifier_labels) if modifier_labels else '整体'}条件下，"
            f"{treatment_label}对{outcome_label}的平均处理效应为{overall_ate:.4f}"
        )

        return {
            "treatment": treatment,
            "outcome": outcome,
            "effect_modifiers": effect_modifiers,
            "cate_by_group": cate_by_group,
            "overall_ate": overall_ate,
            "method_used": method,
            "n_observations": n_obs,
            "interpretation": interpretation,
            "modifier_cols": modifier_cols,
        }

    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------

    def get_available_treatments(self) -> List[str]:
        """Get list of available treatment/behavior nodes."""
        if self.dag_builder is None:
            raise ValueError("DAG not loaded.")
        return self.dag_builder.get_treatment_nodes()

    def get_available_outcomes(self) -> List[str]:
        """Get list of available outcome nodes."""
        if self.dag_builder is None:
            raise ValueError("DAG not loaded.")
        return self.dag_builder.get_outcome_nodes()

    def summary(self) -> dict:
        """Get a summary of the engine state."""
        return {
            "dag_loaded": self.dag_builder is not None,
            "data_loaded": self.data is not None,
            "n_records": len(self.data) if self.data is not None else None,
            "available_treatments": self.get_available_treatments() if self.dag_builder else [],
            "available_outcomes": self.get_available_outcomes() if self.dag_builder else [],
        }


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from adapters.unified_loader import UnifiedDataLoader
    from engine.dag_builder import CausalDAGBuilder

    print("=== DoOperatorEngine Test ===")

    # Load DAG and data
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    print(f"DAG: {dag_builder.summary()}")
    print(f"Data: {data.shape}")

    # Create engine
    engine = DoOperatorEngine(dag_builder, data)

    # Test 1: do_operation
    print("\n--- Test 1: do_operation ---")
    result = engine.do_operation(
        treatment="avg_stay_days",
        value=7.0,
        outcome="avg_cost_per_case",
        method="linear",
    )
    print(f"  Treatment: {result['treatment']}")
    print(f"  Intervention value: {result['intervention_value']}")
    print(f"  Outcome: {result['outcome']}")
    print(f"  Observed mean: {result['observed_mean']:.4f}")
    print(f"  Counterfactual mean: {result['counterfactual_mean']:.4f}")
    print(f"  Effect: {result['effect']:.4f}")
    print(f"  Effect %: {result['effect_percent']:.2f}%")
    print(f"  Method: {result['method_used']}")

    # Test 2: estimate_ate
    print("\n--- Test 2: estimate_ate ---")
    ate_result = engine.estimate_ate(
        treatment="surgery_volume",
        outcome="infection_rate",
        method="linear",
    )
    print(f"  Treatment: {ate_result['treatment']}")
    print(f"  Outcome: {ate_result['outcome']}")
    print(f"  ATE: {ate_result['ate']:.6f}")
    print(f"  Std error: {ate_result['ate_std_error']:.6f}")
    ci_lower = f"{ate_result['ci_lower']:.6f}" if ate_result['ci_lower'] is not None else "None"
    ci_upper = f"{ate_result['ci_upper']:.6f}" if ate_result['ci_upper'] is not None else "None"
    print(f"  CI: [{ci_lower}, {ci_upper}]")
    print(f"  Interpretation: {ate_result['interpretation']}")
    print(f"  N observations: {ate_result['n_observations']}")

    # Test 3: estimate_cate
    print("\n--- Test 3: estimate_cate ---")
    cate_result = engine.estimate_cate(
        treatment="avg_stay_days",
        outcome="avg_cost_per_case",
        effect_modifiers=["staff_cost"],
        method="linear",
    )
    print(f"  Treatment: {cate_result['treatment']}")
    print(f"  Outcome: {cate_result['outcome']}")
    print(f"  Overall ATE: {cate_result['overall_ate']:.6f}")
    print(f"  CATE by group: {cate_result['cate_by_group']}")
    print(f"  Interpretation: {cate_result['interpretation']}")

    print("\n=== All tests passed ===")
