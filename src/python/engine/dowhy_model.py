"""DoWhy causal model wrapper - bridges DAG + data to DoWhy inference."""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any

import dowhy
from dowhy import CausalModel

import networkx as nx

from .dag_builder import CausalDAGBuilder


class DoWhyModelWrapper:
    """Wrap DoWhy causal inference with DAG and aligned data.

    Takes a CausalDAGBuilder and UnifiedDataLoader, builds a DoWhy CausalModel,
    and exposes high-level methods for effect identification and estimation.

    The wrapper maps DAG node IDs to DataFrame column names using the
    `source` field in dag_config.yaml, then constructs a DoWhy model
    ready for identify_effect() and estimate_effect().
    """

    def __init__(
        self,
        dag_builder: Optional[CausalDAGBuilder] = None,
        data: Optional[pd.DataFrame] = None,
        common_causes: Optional[List[str]] = None,
        effect_modifiers: Optional[List[str]] = None,
        instrument: Optional[str] = None,
    ):
        """Initialize DoWhy model wrapper.

        Args:
            dag_builder: CausalDAGBuilder instance (already built).
                        If None, must call from_dag() later.
            data: Aligned DataFrame from UnifiedDataLoader.
                  If None, must call set_data() later.
            common_causes: List of common cause (confounder) node IDs.
                          If None, inferred from DAG.
            effect_modifiers: List of effect modifier node IDs (heterogeneity).
                              If None, uses all resource/patient nodes.
            instrument: Optional instrument variable node ID.
        """
        self.dag_builder = dag_builder
        self.data = data
        self._column_to_node: Dict[str, str] = {}  # e.g. "his_patient_count" -> "patient_count"
        self._node_to_column: Dict[str, str] = {}  # e.g. "patient_count" -> "his_patient_count"
        self._common_causes = common_causes or []
        self._effect_modifiers = effect_modifiers or []
        self._instrument = instrument
        self._model: Optional[CausalModel] = None

    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------

    def from_dag(
        self,
        dag_builder: CausalDAGBuilder,
        data: pd.DataFrame,
        treatment: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> "DoWhyModelWrapper":
        """Build a DoWhy model from DAG and data.

        Uses the `source` field in dag_config.yaml to map node IDs to
        DataFrame column names (with prefix like "his_", "quality_", "finance_").

        Args:
            dag_builder: Already-built CausalDAGBuilder.
            data: Aligned DataFrame from UnifiedDataLoader.align_by_dept_month().
            treatment: Optional default treatment node ID.
            outcome: Optional default outcome node ID.

        Returns:
            self (for chaining).
        """
        self.dag_builder = dag_builder
        self.data = data.copy() if data is not None else None

        # Build node <-> column mappings
        self._build_column_mapping()

        # Auto-infer common causes (resource + patient nodes)
        if not self._common_causes:
            self._common_causes = (
                self.dag_builder.get_confounder_nodes()
            )

        # Auto-infer effect modifiers
        if not self._effect_modifiers:
            self._effect_modifiers = (
                self.dag_builder.get_confounder_nodes()
            )

        # Build DoWhy model if treatment + outcome provided
        if treatment and outcome:
            self._build_model(treatment, outcome)

        return self

    def set_variables(
        self,
        treatment: str,
        outcome: str,
        common_causes: Optional[List[str]] = None,
        effect_modifiers: Optional[List[str]] = None,
        instruments: Optional[List[str]] = None,
    ) -> "DoWhyModelWrapper":
        """Set or update causal variables and rebuild model.

        Args:
            treatment: Treatment node ID (must exist in DAG).
            outcome: Outcome node ID (must exist in DAG).
            common_causes: Override list of common cause node IDs.
            effect_modifiers: Override list of effect modifier node IDs.
            instruments: Override list of instrument variable node IDs.

        Returns:
            self (for chaining).
        """
        if common_causes is not None:
            self._common_causes = common_causes
        if effect_modifiers is not None:
            self._effect_modifiers = effect_modifiers

        self._build_model(treatment, outcome, instruments or None)
        return self

    def set_data(self, data: pd.DataFrame) -> "DoWhyModelWrapper":
        """Update the data without rebuilding the model.

        Args:
            data: New aligned DataFrame.

        Returns:
            self (for chaining).
        """
        self.data = data.copy()
        return self

    # -------------------------------------------------------------------------
    # Model construction
    # -------------------------------------------------------------------------

    def _build_column_mapping(self) -> None:
        """Build bidirectional mapping between DAG node IDs and DataFrame columns."""
        self._column_to_node.clear()
        self._node_to_column.clear()

        if self.dag_builder is None or self.data is None:
            return

        # Map each DAG node to its DataFrame column via `source` field
        for node_id, attrs in self.dag_builder.graph.nodes(data=True):
            source: str = attrs.get("source", "")
            if not source:
                continue

            # Source can be "his_monthly.patient_count", "quality_monthly.infection_rate", etc.
            parts = source.split(".")
            prefix = parts[0]  # e.g. "his_monthly"
            col_name = parts[1] if len(parts) > 1 else node_id

            # Determine column prefix based on source table name
            if prefix.startswith("his"):
                col_with_prefix = f"his_{col_name}"
            elif prefix.startswith("quality"):
                col_with_prefix = f"quality_{col_name}"
            elif prefix.startswith("finance"):
                col_with_prefix = f"finance_{col_name}"
            else:
                col_with_prefix = col_name

            # Verify column exists in DataFrame
            if col_with_prefix in self.data.columns:
                self._node_to_column[node_id] = col_with_prefix
                self._column_to_node[col_with_prefix] = node_id

        # For nodes without a source (e.g. patient_severity), try direct column name
        for node_id in self.dag_builder.graph.nodes():
            if node_id not in self._node_to_column:
                # Try common column name patterns
                for prefix in ["his_", "quality_", "finance_"]:
                    candidate = f"{prefix}{node_id}"
                    if candidate in self.data.columns:
                        self._node_to_column[node_id] = candidate
                        self._column_to_node[candidate] = node_id
                        break

    def _build_model(
        self,
        treatment: str,
        outcome: str,
        instruments: Optional[List[str]] = None,
    ) -> None:
        """Build the DoWhy CausalModel.

        Args:
            treatment: Treatment node ID.
            outcome: Outcome node ID.
            instruments: Optional list of instrument node IDs.
        """
        if self.dag_builder is None or self.data is None:
            raise ValueError("dag_builder and data must be set before building model")

        # Map node IDs to column names
        treatment_col = self._node_to_column.get(treatment, treatment)
        outcome_col = self._node_to_column.get(outcome, outcome)

        # Ensure columns exist
        if treatment_col not in self.data.columns:
            raise ValueError(
                f"Treatment column '{treatment_col}' (from node '{treatment}') "
                f"not found in DataFrame. Available: {list(self.data.columns)}"
            )
        if outcome_col not in self.data.columns:
            raise ValueError(
                f"Outcome column '{outcome_col}' (from node '{outcome}') "
                f"not found in DataFrame. Available: {list(self.data.columns)}"
            )

        # Map common causes to column names
        common_cause_cols: List[str] = []
        for cc in self._common_causes:
            col = self._node_to_column.get(cc, cc)
            if col in self.data.columns:
                common_cause_cols.append(col)
            elif cc in self.data.columns:
                common_cause_cols.append(cc)

        # Map instruments to column names
        instrument_cols: List[str] = []
        if instruments:
            for inst in instruments:
                col = self._node_to_column.get(inst, inst)
                if col in self.data.columns:
                    instrument_cols.append(col)

        # Build DOT string from DAG for DoWhy
        dot_str = self.dag_builder.to_dot()

        # Prepare effect modifiers (columns that modify treatment effect)
        effect_modifier_cols: List[str] = []
        for em in self._effect_modifiers:
            col = self._node_to_column.get(em, em)
            if col in self.data.columns and col not in [treatment_col, outcome_col]:
                effect_modifier_cols.append(col)

        # Remove outcome from effect modifiers if present
        effect_modifier_cols = [c for c in effect_modifier_cols if c != outcome_col]

        # Drop rows with NaN in treatment or outcome (DoWhy requirement)
        df_clean = self.data.dropna(subset=[treatment_col, outcome_col]).copy()

        # DoWhy CausalModel accepts treatment as string or list
        treatments: Union[str, List[str]] = treatment_col

        # Build common causes identifier string for DoWhy
        common_causes_str = common_cause_cols if common_cause_cols else None

        # Create a DoWhy-compatible graph: rename nodes to match DataFrame column names.
        # DoWhy expects graph node names to match column names in the DataFrame.
        dowhy_graph = nx.DiGraph()
        node_id_to_column = self._node_to_column

        for node_id, attrs in self.dag_builder.graph.nodes(data=True):
            col_name = node_id_to_column.get(node_id, node_id)
            dowhy_graph.add_node(
                col_name,
                type=attrs.get("type", "unknown"),
                label=attrs.get("label", col_name),
            )

        for from_node, to_node, edge_attrs in self.dag_builder.graph.edges(data=True):
            from_col = node_id_to_column.get(from_node, from_node)
            to_col = node_id_to_column.get(to_node, to_node)
            dowhy_graph.add_edge(
                from_col,
                to_col,
                description=edge_attrs.get("description", ""),
            )

        # Create DoWhy model with column-name graph
        self._model = CausalModel(
            data=df_clean,
            treatment=treatments,
            outcome=outcome_col,
            common_causes=common_causes_str,
            effect_modifiers=effect_modifier_cols if effect_modifier_cols else None,
            instruments=instrument_cols if instrument_cols else None,
            graph=dowhy_graph,
            identify_vars=True,
        )

    # -------------------------------------------------------------------------
    # Identification
    # -------------------------------------------------------------------------

    def identify_effect(
        self,
        treatment: Optional[str] = None,
        outcome: Optional[str] = None,
        method_name: Optional[str] = None,
    ) -> dict:
        """Identify causal effect using DoWhy's identifiability analysis.

        Args:
            treatment: Treatment node ID (overrides model default).
            outcome: Outcome node ID (overrides model default).
            method_name: Identification method ("auto", "backdoor", "iv", etc.).

        Returns:
            Dict with identification result and estimand.
        """
        # Rebuild model if treatment/outcome changed
        if treatment and outcome and self._model is None:
            self._build_model(treatment, outcome)
        elif treatment and outcome:
            # Check if current model matches
            current_t = self._model._treatment
            current_o = self._model._outcome
            current_t_val = current_t[0] if isinstance(current_t, list) else current_t
            current_o_val = current_o[0] if isinstance(current_o, list) else current_o
            treatment_col = self._node_to_column.get(treatment, treatment)
            outcome_col = self._node_to_column.get(outcome, outcome)
            if current_t_val != treatment_col or current_o_val != outcome_col:
                self._build_model(treatment, outcome)

        if self._model is None:
            raise ValueError(
                "No model available. Call from_dag() or set_variables() first."
            )

        # Only pass method_name if explicitly specified (None triggers DoWhy default)
        if method_name is not None:
            identified_estimand = self._model.identify_effect(method_name=method_name)
        else:
            identified_estimand = self._model.identify_effect()

        return {
            "identified_estimand": identified_estimand,
            "estimand_type": str(identified_estimand.estimand_type)
                if identified_estimand else None,
            "backdoor_paths": str(identified_estimand.backdoor_paths)
                if identified_estimand and hasattr(identified_estimand, "backdoor_paths")
                else None,
            "instrumental_vars": str(identified_estimand.instrumental_vars)
                if identified_estimand and hasattr(identified_estimand, "instrumental_vars")
                else None,
        }

    def get_identified_estimand(self) -> Any:
        """Get the identified estimand object (for use with estimate_effect).

        Returns:
            DoWhy IdentifiedEstimand object.
        """
        if self._model is None:
            raise ValueError("No model available. Call from_dag() or set_variables() first.")
        return self._model.identify_effect()

    # -------------------------------------------------------------------------
    # Accessors
    # -------------------------------------------------------------------------

    @property
    def model(self) -> Optional[CausalModel]:
        """Get the underlying DoWhy CausalModel."""
        return self._model

    @property
    def column_mapping(self) -> Dict[str, str]:
        """Get node -> DataFrame column mapping."""
        return dict(self._node_to_column)

    def get_column_for_node(self, node_id: str) -> Optional[str]:
        """Get the DataFrame column name for a DAG node ID.

        Args:
            node_id: DAG node ID.

        Returns:
            Column name or None if not found.
        """
        return self._node_to_column.get(node_id)

    def get_node_for_column(self, column: str) -> Optional[str]:
        """Get the DAG node ID for a DataFrame column name.

        Args:
            column: DataFrame column name.

        Returns:
            Node ID or None if not found.
        """
        return self._column_to_node.get(column)

    def summary(self) -> dict:
        """Get a summary of the current model state.

        Returns:
            Dict with model info, variable mappings, and data shape.
        """
        return {
            "has_model": self._model is not None,
            "node_column_map": dict(self._node_to_column),
            "column_node_map": dict(self._column_to_node),
            "common_causes": self._common_causes,
            "effect_modifiers": self._effect_modifiers,
            "data_shape": self.data.shape if self.data is not None else None,
            "data_columns": list(self.data.columns) if self.data is not None else None,
        }


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Add parent directory to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from adapters.unified_loader import UnifiedDataLoader
    from engine.dag_builder import CausalDAGBuilder

    print("=== DoWhyModelWrapper Test ===")

    # Load DAG
    dag_builder = CausalDAGBuilder()
    graph = dag_builder.build_from_yaml()
    print(f"DAG: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"  Treatment nodes: {dag_builder.get_treatment_nodes()}")
    print(f"  Outcome nodes: {dag_builder.get_outcome_nodes()}")
    print(f"  Confounder nodes: {dag_builder.get_confounder_nodes()}")

    # Load data
    loader = UnifiedDataLoader()
    merged = loader.align_by_dept_month()
    print(f"\nData shape: {merged.shape}")
    print(f"Columns: {list(merged.columns)}")

    # Build DoWhy model
    model_wrapper = DoWhyModelWrapper()

    treatment = "avg_stay_days"
    outcome = "avg_cost_per_case"

    model_wrapper.from_dag(dag_builder, merged, treatment=treatment, outcome=outcome)
    print(f"\nModel built for treatment='{treatment}', outcome='{outcome}'")
    print(f"Column mapping: {model_wrapper.column_mapping}")

    # Identify effect
    ident_result = model_wrapper.identify_effect()
    print(f"\nIdentification result type: {ident_result['estimand_type']}")
    print(f"  backdoor_paths: {ident_result['backdoor_paths']}")

    print(f"\nSummary: {model_wrapper.summary()}")
    print("\n=== Test passed ===")
