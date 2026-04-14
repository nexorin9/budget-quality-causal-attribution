"""FastAPI application for budget-quality-causal-attribution.

Provides REST API endpoints for:
- GET /attribution?outcome={outcome} — returns attribution results JSON
- GET /counterfactual?treatment={treatment}&value={value}&outcome={outcome} — returns counterfactual results JSON
- GET /dag — returns DOT format DAG
"""

import sys
from pathlib import Path
from typing import Optional, List

# Add src/python to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from engine.dag_builder import CausalDAGBuilder
from engine.do_operator_engine import DoOperatorEngine
from engine.attribution_engine import AttributionEngine
from engine.counterfactual_enumerator import CounterfactualEnumerator
from adapters.unified_loader import UnifiedDataLoader

# ============================================================================
# App setup
# ============================================================================

app = FastAPI(
    title="预算-质量因果归因 API",
    description="读取HIS业务数据、质控评分和财务预算数据，构建因果DAG，执行do-算子反事实推断",
    version="1.0.0",
)

# CORS for TypeScript client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global engine instances (initialized on startup)
_dag_builder: Optional[CausalDAGBuilder] = None
_data: Optional[pd.DataFrame] = None
_do_engine: Optional[DoOperatorEngine] = None
_attr_engine: Optional[AttributionEngine] = None
_counterfactual_enum: Optional[CounterfactualEnumerator] = None


@app.on_event("startup")
def startup_event():
    """Initialize causal engines and load data on startup."""
    global _dag_builder, _data, _do_engine, _attr_engine, _counterfactual_enum

    # Determine base path (budget-quality-causal-attribution/)
    base_path = Path(__file__).parent.parent.parent.parent

    # Build DAG
    _dag_builder = CausalDAGBuilder()
    _dag_builder.build_from_yaml(config_path=str(base_path / "config" / "dag_config.yaml"))

    # Load and align data
    loader = UnifiedDataLoader(base_path=str(base_path))
    _data = loader.align_by_dept_month()

    # Initialize engines
    _do_engine = DoOperatorEngine(_dag_builder, _data)
    _attr_engine = AttributionEngine(engine=_do_engine)
    _counterfactual_enum = CounterfactualEnumerator(engine=_do_engine)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/attribution")
def get_attribution(
    outcome: str = Query(..., description="Outcome variable name (e.g., avg_cost_per_case)"),
    method: str = Query("path_analysis", description="Decomposition method: path_analysis, counterfactual, variance_decomposition"),
) -> dict:
    """Compute attribution decomposition for a given outcome.

    Returns JSON with:
    - outcome, method, treatments
    - attribution_percentages (dict)
    - direct_effects, indirect_effects, total_effects
    - path_details, mediation_paths
    """
    if _attr_engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    try:
        result = _attr_engine.decompose_effects(
            outcome=outcome,
            method=method,
        )
        return {
            "success": True,
            "outcome": result["outcome"],
            "outcome_label": result.get("outcome_label", outcome),
            "method": result["method"],
            "treatments": result["treatments"],
            "attribution_percentages": result["attribution_percentages"],
            "direct_effects": result["direct_effects"],
            "indirect_effects": result["indirect_effects"],
            "total_effects": result["total_effects"],
            "mediators": result.get("mediators", []),
            "decomposition_table": result.get("decomposition_table", []).to_dict() if hasattr(result.get("decomposition_table"), "to_dict") else result.get("decomposition_table", []),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Attribution computation failed: {str(e)}")


@app.get("/counterfactual")
def get_counterfactual(
    treatment: str = Query(..., description="Treatment variable name (e.g., surgery_volume)"),
    value: str = Query(..., description="Intervention value (e.g., +10%, -5%, 100)"),
    outcome: Optional[str] = Query(None, description="Outcome variable (default: avg_cost_per_case)"),
) -> dict:
    """Execute do-operator counterfactual inference.

    Computes the counterfactual outcome if the treatment were set to the given value.

    Returns JSON with:
    - treatment, value, outcome
    - baseline_value, counterfactual_value, effect
    - effect_direction (increase/decrease/no_change)
    """
    if _do_engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    if outcome is None:
        outcome = "avg_cost_per_case"

    try:
        result = _do_engine.do_operation(
            treatment=treatment,
            value=value,
            outcome=outcome,
            method="linear",
        )
        return {
            "success": True,
            "treatment": treatment,
            "value": value,
            "outcome": outcome,
            "baseline_value": result.get("baseline_value", 0),
            "counterfactual_value": result.get("counterfactual_value", 0),
            "effect": result.get("effect", 0),
            "effect_direction": result.get("effect_direction", "no_change"),
            "method": result.get("method", "linear"),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Counterfactual inference failed: {str(e)}")


@app.get("/counterfactual/enumerate")
def enumerate_counterfactuals(
    outcome: str = Query("avg_cost_per_case", description="Outcome variable name"),
    treatments: Optional[str] = Query(None, description="Comma-separated treatment variables (default: all)"),
    top_k: int = Query(10, description="Number of top counterfactuals to return"),
) -> dict:
    """Enumerate all possible counterfactual scenarios and their impacts.

    Returns JSON with sorted list of treatment interventions and their effects.
    """
    if _counterfactual_enum is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    try:
        treatment_list = [t.strip() for t in treatments.split(",")] if treatments else None

        results = _counterfactual_enum.enumerate_treatments(
            outcome=outcome,
            treatments=treatment_list,
            top_k=top_k,
        )

        return {
            "success": True,
            "outcome": outcome,
            "treatments": treatment_list,
            "counterfactuals": results,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Enumeration failed: {str(e)}")


@app.get("/dag")
def get_dag(
    format: str = Query("dot", description="Output format: dot, json, summary"),
) -> dict:
    """Return the causal DAG in specified format.

    - dot: Returns DOT format string for visualization
    - json: Returns node/edge structure as JSON
    - summary: Returns basic DAG statistics
    """
    if _dag_builder is None:
        raise HTTPException(status_code=503, detail="DAG not initialized")

    if format == "dot":
        dot_output = _dag_builder.to_dot()
        return {
            "format": "dot",
            "dot": dot_output,
        }
    elif format == "json":
        nodes = []
        for node_id in _dag_builder.graph.nodes():
            info = _dag_builder.get_node_info(node_id)
            nodes.append({
                "id": node_id,
                "type": info.get("type", "unknown"),
                "label": info.get("label", node_id),
                "description": info.get("description", ""),
            })

        edges = []
        for from_node, to_node in _dag_builder.graph.edges():
            edges.append({
                "from": from_node,
                "to": to_node,
            })

        return {
            "format": "json",
            "nodes": nodes,
            "edges": edges,
        }
    elif format == "summary":
        summary = _dag_builder.summary()
        return {
            "format": "summary",
            **summary,
        }
    else:
        raise HTTPException(status_code=400, detail=f"Unknown format: {format}. Use: dot, json, summary")


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""
    return {
        "status": "ok",
        "dag_loaded": _dag_builder is not None,
        "data_loaded": _data is not None,
        "data_shape": _data.shape if _data is not None else None,
    }


@app.get("/")
def root() -> dict:
    """API root information."""
    return {
        "name": "预算-质量因果归因 API",
        "version": "1.0.0",
        "endpoints": [
            "GET /attribution?outcome={outcome}&method={method}",
            "GET /counterfactual?treatment={treatment}&value={value}&outcome={outcome}",
            "GET /counterfactual/enumerate?outcome={outcome}&treatments={treatments}&top_k={top_k}",
            "GET /dag?format={dot|json|summary}",
            "GET /health",
        ],
    }
