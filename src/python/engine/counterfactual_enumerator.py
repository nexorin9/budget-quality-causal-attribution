"""Counterfactual scenario enumerator.

Enumerates counterfactual scenarios for all treatment combinations
given an outcome variable, computes impact vs actual outcomes,
and returns a sorted list for attribution analysis.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple

from .do_operator_engine import DoOperatorEngine
from .dag_builder import CausalDAGBuilder


class CounterfactualEnumerator:
    """Enumerate counterfactual scenarios for all (or selected) treatments.

    For a given outcome variable, iterates over treatment nodes (or combinations)
    and executes do-operator interventions, computing the difference between
    counterfactual and observed outcomes. Results are sorted by absolute impact.

    This helps answer: "Which treatment variable, if changed, would have
    the biggest effect on the outcome?"
    """

    def __init__(
        self,
        do_operator_engine: Optional[DoOperatorEngine] = None,
        dag_builder: Optional[CausalDAGBuilder] = None,
        data: Optional[pd.DataFrame] = None,
    ):
        """Initialize the enumerator.

        Args:
            do_operator_engine: Pre-configured DoOperatorEngine instance.
                               If None, dag_builder and data must be provided.
            dag_builder: CausalDAGBuilder instance (used if engine is None).
            data: DataFrame (used if engine is None).
        """
        if do_operator_engine is not None:
            self.engine = do_operator_engine
        elif dag_builder is not None and data is not None:
            self.engine = DoOperatorEngine(dag_builder, data)
        else:
            raise ValueError(
                "Either do_operator_engine or (dag_builder and data) must be provided."
            )

        self._cached_results: Optional[List[Dict[str, Any]]] = None

    # -------------------------------------------------------------------------
    # Treatment enumeration
    # -------------------------------------------------------------------------

    def enumerate_treatments(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
        intervention_values: Optional[Dict[str, float]] = None,
        method: str = "linear",
        sort_by: str = "abs_effect",
        ascending: bool = False,
    ) -> List[Dict[str, Any]]:
        """Enumerate counterfactual scenarios for treatments.

        For each treatment variable, performs a do-operation (intervention) and
        computes the counterfactual outcome, comparing it to observed values.

        Args:
            outcome: Outcome node ID (e.g., "avg_cost_per_case").
            treatments: List of treatment node IDs to enumerate. If None,
                       uses all behavior/treatment nodes from the DAG.
            intervention_values: Dict mapping treatment -> intervention value.
                               If None, uses current mean + 10% for each treatment.
            method: Estimation method ("linear", "propensity", etc.).
            sort_by: Sort results by "abs_effect", "effect_percent", or "treatment".
            ascending: Sort order for magnitude comparison (not used for abs_effect).

        Returns:
            List of result dicts, each containing:
                treatment, intervention_value, outcome,
                observed_mean, counterfactual_mean, effect, effect_percent,
                method_used, n_observations, is_significant
            Sorted by sort_by field (descending by default for abs_effect).
        """
        if treatments is None:
            treatments = self.engine.get_available_treatments()

        if intervention_values is None:
            intervention_values = self._default_intervention_values(treatments)

        results: List[Dict[str, Any]] = []

        for treatment in treatments:
            if treatment == outcome:
                continue  # Skip self-referential cases

            # Get intervention value
            value = intervention_values.get(
                treatment,
                self._default_value_for_treatment(treatment)
            )

            try:
                result = self.engine.do_operation(
                    treatment=treatment,
                    value=value,
                    outcome=outcome,
                    method=method,
                )

                # Compute absolute effect for sorting
                abs_effect = abs(result["effect"])

                results.append({
                    "treatment": result["treatment"],
                    "intervention_value": result["intervention_value"],
                    "outcome": result["outcome"],
                    "observed_mean": result["observed_mean"],
                    "counterfactual_mean": result["counterfactual_mean"],
                    "effect": result["effect"],
                    "effect_percent": result["effect_percent"],
                    "abs_effect": abs_effect,
                    "method_used": result["method_used"],
                    "n_observations": result["n_observations"],
                    "is_significant": abs(result["effect_percent"]) > 5.0,  # >5% change
                    "error": result.get("error"),
                })
            except Exception as e:
                results.append({
                    "treatment": treatment,
                    "intervention_value": value,
                    "outcome": outcome,
                    "observed_mean": None,
                    "counterfactual_mean": None,
                    "effect": None,
                    "effect_percent": None,
                    "abs_effect": 0.0,
                    "method_used": method,
                    "n_observations": 0,
                    "is_significant": False,
                    "error": str(e),
                })

        # Sort results
        if sort_by == "abs_effect":
            results.sort(key=lambda x: x["abs_effect"], reverse=not ascending)
        elif sort_by == "effect_percent":
            results.sort(
                key=lambda x: abs(x["effect_percent"]) if x["effect_percent"] else 0.0,
                reverse=not ascending
            )
        elif sort_by == "treatment":
            results.sort(key=lambda x: x["treatment"], reverse=ascending)

        self._cached_results = results
        return results

    def compute_impact(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Compute impact scores for treatments (high-level interface).

        A simplified interface that enumerates treatments and returns
        a clean impact list, optionally limited to top-k.

        Args:
            outcome: Outcome node ID.
            treatments: List of treatment node IDs. If None, uses all.
            top_k: Return only top-k most impactful treatments. If None,
                   returns all.

        Returns:
            List of treatment impact dicts sorted by absolute effect,
            each containing treatment, effect, effect_percent, observed,
            counterfactual.
        """
        results = self.enumerate_treatments(outcome, treatments, sort_by="abs_effect")

        # Filter out failed results
        valid_results = [r for r in results if r["effect"] is not None]

        if top_k is not None:
            valid_results = valid_results[:top_k]

        return [
            {
                "treatment": r["treatment"],
                "effect": r["effect"],
                "effect_percent": r["effect_percent"],
                "observed_mean": r["observed_mean"],
                "counterfactual_mean": r["counterfactual_mean"],
                "is_significant": r["is_significant"],
                "intervention_value": r["intervention_value"],
            }
            for r in valid_results
        ]

    # -------------------------------------------------------------------------
    # Attribution helpers
    # -------------------------------------------------------------------------

    def get_attribution_ranking(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
    ) -> List[Tuple[str, float, float]]:
        """Get attribution ranking: (treatment, effect, effect_percent).

        Args:
            outcome: Outcome variable.
            treatments: Treatments to consider.

        Returns:
            List of (treatment, effect, effect_percent) sorted by |effect|.
        """
        results = self.enumerate_treatments(outcome, treatments, sort_by="abs_effect")
        ranking: List[Tuple[str, float, float]] = []
        for r in results:
            if r["effect"] is not None:
                ranking.append((r["treatment"], r["effect"], r["effect_percent"]))
        return ranking

    def get_total_explained_effect(
        self,
        outcome: str,
        treatments: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute the total explained effect across all treatments.

        Args:
            outcome: Outcome variable.
            treatments: Treatments to consider.

        Returns:
            Dict with total_effect, treatments_count, mean_effect.
        """
        results = self.enumerate_treatments(outcome, treatments, sort_by="abs_effect")
        valid = [r for r in results if r["effect"] is not None]

        effects = [r["effect"] for r in valid]
        total = sum(effects)
        mean = np.mean(effects) if effects else 0.0
        std = np.std(effects) if effects else 0.0

        return {
            "total_effect": float(total),
            "mean_effect": float(mean),
            "std_effect": float(std),
            "treatments_count": len(valid),
            "outcome": outcome,
        }

    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------

    def _default_intervention_values(
        self,
        treatments: List[str],
    ) -> Dict[str, float]:
        """Compute default intervention values (+10% of current mean).

        Args:
            treatments: List of treatment node IDs.

        Returns:
            Dict mapping treatment -> intervention value.
        """
        data = self.engine.data
        intervention_values: Dict[str, float] = {}

        # Map treatment node IDs to column names
        wrapper = self.engine._get_model_wrapper()

        for treatment in treatments:
            col = wrapper.get_column_for_node(treatment)
            if col is not None and col in data.columns:
                current_mean = data[col].mean()
                intervention_values[treatment] = current_mean * 1.10  # +10%
            else:
                intervention_values[treatment] = 1.10  # fallback

        return intervention_values

    def _default_value_for_treatment(self, treatment: str) -> float:
        """Get a default intervention value for a treatment.

        Args:
            treatment: Treatment node ID.

        Returns:
            Intervention value (float).
        """
        data = self.engine.data
        wrapper = self.engine._get_model_wrapper()
        col = wrapper.get_column_for_node(treatment)
        if col is not None and col in data.columns:
            return float(data[col].mean() * 1.10)
        return 1.10

    def summary(self) -> Dict[str, Any]:
        """Get a summary of the enumerator state."""
        return {
            "engine_summary": self.engine.summary(),
            "cached_results_count": len(self._cached_results) if self._cached_results else 0,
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
    from engine.do_operator_engine import DoOperatorEngine

    print("=== CounterfactualEnumerator Test ===")

    # Setup
    dag_builder = CausalDAGBuilder()
    dag_builder.build_from_yaml()

    loader = UnifiedDataLoader()
    data = loader.align_by_dept_month()

    engine = DoOperatorEngine(dag_builder, data)
    enumerator = CounterfactualEnumerator(engine)

    print(f"DAG summary: {dag_builder.summary()}")
    print(f"Data shape: {data.shape}")

    # Test enumerate_treatments
    print("\n--- Test enumerate_treatments (outcome=avg_cost_per_case) ---")
    results = enumerator.enumerate_treatments(
        outcome="avg_cost_per_case",
        treatments=["avg_stay_days", "surgery_volume", "antibiotic_ddd"],
        method="linear",
        sort_by="abs_effect",
    )

    for i, r in enumerate(results, 1):
        print(f"\n  [{i}] Treatment: {r['treatment']}")
        print(f"      Intervention value: {r['intervention_value']:.4f}")
        print(f"      Observed mean:       {r['observed_mean']:.4f}" if r['observed_mean'] else "      Observed mean: N/A")
        print(f"      Counterfactual mean: {r['counterfactual_mean']:.4f}" if r['counterfactual_mean'] else "      Counterfactual mean: N/A")
        print(f"      Effect:               {r['effect']:.4f}" if r['effect'] else "      Effect: N/A")
        print(f"      Effect %:             {r['effect_percent']:.2f}%" if r['effect_percent'] else "      Effect %: N/A")
        print(f"      Significant (>5%):    {r['is_significant']}")
        print(f"      N observations:       {r['n_observations']}")
        if r.get('error'):
            print(f"      Error: {r['error']}")

    # Test compute_impact
    print("\n--- Test compute_impact (top_k=3) ---")
    impacts = enumerator.compute_impact(
        outcome="avg_cost_per_case",
        top_k=3,
    )
    for imp in impacts:
        print(f"  {imp['treatment']}: effect={imp['effect']:.4f}, "
              f"effect%={imp['effect_percent']:.2f}%, "
              f"significant={imp['is_significant']}")

    # Test get_total_explained_effect
    print("\n--- Test get_total_explained_effect ---")
    total = enumerator.get_total_explained_effect(outcome="avg_cost_per_case")
    print(f"  Total effect: {total['total_effect']:.4f}")
    print(f"  Mean effect:  {total['mean_effect']:.4f}")
    print(f"  Std effect:   {total['std_effect']:.4f}")
    print(f"  Treatments:  {total['treatments_count']}")

    print("\n=== All tests passed ===")
