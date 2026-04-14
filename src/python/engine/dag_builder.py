"""Causal DAG builder from YAML configuration."""

import networkx as nx
import yaml
from pathlib import Path
from typing import Optional, Any


class CausalDAGBuilder:
    """Build and validate a causal DAG from dag_config.yaml.

    Parses the YAML configuration, constructs a networkx DiGraph,
    validates acyclicity and connectivity, and exports to DOT format.
    """

    def __init__(self, config_path: Optional[str] = None):
        """Initialize DAG builder with a config file.

        Args:
            config_path: Path to dag_config.yaml. If None, uses default
                        path relative to this module's parent directory.
        """
        if config_path is None:
            # Default: ../../../config/dag_config.yaml from engine/
            config_path = Path(__file__).parent.parent.parent.parent / "config" / "dag_config.yaml"
        self.config_path = Path(config_path)
        self._config: Optional[dict] = None
        self._graph: Optional[nx.DiGraph] = None

    # -------------------------------------------------------------------------
    # Loading / building
    # -------------------------------------------------------------------------

    def load_config(self) -> dict:
        """Load and parse the YAML configuration file.

        Returns:
            Parsed configuration dictionary.

        Raises:
            FileNotFoundError: If config file does not exist.
            yaml.YAMLError: If YAML is malformed.
        """
        with open(self.config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)
        return self._config

    @property
    def config(self) -> dict:
        """Get configuration, loading it if not yet loaded."""
        if self._config is None:
            self.load_config()
        return self._config

    def build_from_yaml(self, config_path: Optional[str] = None) -> nx.DiGraph:
        """Build the DAG from a YAML configuration file.

        Args:
            config_path: Optional path override.

        Returns:
            networkx DiGraph representing the causal DAG.
        """
        if config_path is not None:
            self.config_path = Path(config_path)
        self.load_config()

        self._graph = nx.DiGraph()

        # Add nodes
        for node_id, node_def in self.config.get("nodes", {}).items():
            self._graph.add_node(
                node_id,
                type=node_def.get("type", "unknown"),
                label=node_def.get("label", node_id),
                description=node_def.get("description", ""),
                source=node_def.get("source", ""),
            )

        # Add edges
        for edge in self.config.get("edges", []):
            from_node = edge["from"]
            to_node = edge["to"]
            self._graph.add_edge(
                from_node,
                to_node,
                description=edge.get("description", ""),
                weight_range=edge.get("weight_range", []),
            )

        return self._graph

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    def validate(self, graph: Optional[nx.DiGraph] = None) -> dict:
        """Validate the DAG for common issues.

        Checks:
        - Graph is not empty
        - Graph is acyclic (DAG property)
        - All edge endpoints exist as nodes
        - No self-loops

        Args:
            graph: Graph to validate. If None, uses the built graph.

        Returns:
            Dict with validation results: is_valid (bool) and list of issues.
        """
        if graph is None:
            if self._graph is None:
                return {"is_valid": False, "issues": ["No graph loaded or built"]}
            graph = self._graph

        issues: list[str] = []

        if graph.number_of_nodes() == 0:
            issues.append("Graph is empty (no nodes)")

        if graph.number_of_edges() == 0:
            issues.append("Graph has no edges")

        # Check for self-loops
        for node in graph.nodes():
            if graph.has_edge(node, node):
                issues.append(f"Self-loop detected on node: {node}")

        # Check all edges reference existing nodes
        for from_node, to_node in graph.edges():
            if from_node not in graph.nodes():
                issues.append(f"Edge references unknown source node: {from_node}")
            if to_node not in graph.nodes():
                issues.append(f"Edge references unknown target node: {to_node}")

        # Check acyclicity
        try:
            cycles = list(nx.simple_cycles(graph))
            if cycles:
                issues.append(f"Graph contains cycles: {cycles}")
        except Exception as e:
            issues.append(f"Cycle detection error: {e}")

        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
        }

    def assert_valid(self, graph: Optional[nx.DiGraph] = None) -> None:
        """Raise AssertionError if graph is invalid.

        Args:
            graph: Graph to validate.

        Raises:
            AssertionError: If validation fails.
        """
        result = self.validate(graph)
        if not result["is_valid"]:
            raise AssertionError(f"DAG validation failed: {result['issues']}")

    # -------------------------------------------------------------------------
    # DOT export
    # -------------------------------------------------------------------------

    def to_dot(self, graph: Optional[nx.DiGraph] = None) -> str:
        """Export the DAG to DOT format string.

        Uses node type information from the config to color nodes
        according to dot_config.type_colors.

        Args:
            graph: Graph to export. If None, uses the built graph.

        Returns:
            DOT format string.
        """
        if graph is None:
            if self._graph is None:
                raise ValueError("No graph available. Call build_from_yaml first.")
            graph = self._graph

        dot_config = self.config.get("dot_config", {})
        graph_attrs = dot_config.get("graph_attrs", {})
        node_attrs = dot_config.get("node_attrs", {})
        edge_attrs = dot_config.get("edge_attrs", {})
        type_colors = dot_config.get("type_colors", {})

        lines: list[str] = []

        # Graph declaration
        lines.append("digraph causal_dag {")
        for key, val in graph_attrs.items():
            lines.append(f'    {key}="{val}";')
        lines.append("")

        # Node declarations
        for node_id, attrs in graph.nodes(data=True):
            node_type = attrs.get("type", "unknown")
            label = attrs.get("label", node_id)
            fill = type_colors.get(node_type, node_attrs.get("fillcolor", "#E8F4FD"))
            shape = node_attrs.get("shape", "box")
            style = node_attrs.get("style", "rounded,filled")
            fontname = node_attrs.get("fontname", "Microsoft YaHei")
            fontsize = node_attrs.get("fontsize", "10")

            lines.append(
                f'    "{node_id}" [label="{label}" shape={shape} style={style} '
                f'fillcolor="{fill}" fontname="{fontname}" fontsize={fontsize}];'
            )
        lines.append("")

        # Edge declarations
        for from_node, to_node, edge_attrs_data in graph.edges(data=True):
            desc = edge_attrs_data.get("description", "")
            penwidth = edge_attrs.get("penwidth", "1.5")
            arrowsize = edge_attrs.get("arrowsize", "0.8")
            color = edge_attrs.get("color", "#334455")
            # Escape double quotes in description
            desc_escaped = desc.replace('"', '\\"') if desc else ""
            lines.append(
                f'    "{from_node}" -> "{to_node}" [label="{desc_escaped}" '
                f'color="{color}" penwidth={penwidth} arrowsize={arrowsize}];'
            )

        lines.append("}")
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Graph queries
    # -------------------------------------------------------------------------

    @property
    def graph(self) -> nx.DiGraph:
        """Get the built graph."""
        if self._graph is None:
            raise ValueError("Graph not built. Call build_from_yaml first.")
        return self._graph

    def get_nodes_by_type(self, node_type: str) -> list[str]:
        """Get all nodes of a given type.

        Args:
            node_type: Node type (behavior, quality, finance, resource, patient).

        Returns:
            List of node IDs.
        """
        return [
            n for n, attrs in self.graph.nodes(data=True)
            if attrs.get("type") == node_type
        ]

    def get_treatment_nodes(self) -> list[str]:
        """Get treatment/behavior nodes."""
        return self.get_nodes_by_type("behavior")

    def get_outcome_nodes(self) -> list[str]:
        """Get outcome nodes (quality + finance)."""
        return [
            n for n, attrs in self.graph.nodes(data=True)
            if attrs.get("type") in ("quality", "finance")
        ]

    def get_confounder_nodes(self) -> list[str]:
        """Get confounder nodes (resource + patient)."""
        return [
            n for n, attrs in self.graph.nodes(data=True)
            if attrs.get("type") in ("resource", "patient")
        ]

    def get_ancestors(self, node: str) -> set[str]:
        """Get all ancestor nodes of a given node (nodes that can reach it)."""
        return nx.ancestors(self.graph, node)

    def get_descendants(self, node: str) -> set[str]:
        """Get all descendant nodes of a given node (nodes reachable from it)."""
        return nx.descendants(self.graph, node)

    def get_paths(self, source: str, target: str) -> list[list[str]]:
        """Get all directed paths from source to target.

        Args:
            source: Source node ID.
            target: Target node ID.

        Returns:
            List of paths, each path is a list of node IDs.
        """
        try:
            return list(nx.all_simple_paths(self.graph, source, target))
        except nx.NetworkXNoPath:
            return []

    def get_direct_effect_parents(self, node: str) -> list[str]:
        """Get direct parent nodes (direct causes) of a node."""
        return list(self.graph.predecessors(node))

    def get_direct_effect_children(self, node: str) -> list[str]:
        """Get direct child nodes (direct effects) of a node."""
        return list(self.graph.successors(node))

    def get_node_info(self, node: str) -> dict:
        """Get full information about a node.

        Args:
            node: Node ID.

        Returns:
            Dict with node attributes, parents, children, ancestors count,
            descendants count.
        """
        if node not in self.graph:
            raise KeyError(f"Node '{node}' not found in graph")

        attrs = dict(self.graph.nodes[node])
        return {
            **attrs,
            "id": node,
            "parents": self.get_direct_effect_parents(node),
            "children": self.get_direct_effect_children(node),
            "ancestor_count": len(self.get_ancestors(node)),
            "descendant_count": len(self.get_descendants(node)),
        }

    def summary(self) -> dict:
        """Get a summary of the DAG.

        Returns:
            Dict with node counts by type, edge count, validation status.
        """
        node_types: dict[str, int] = {}
        for _, attrs in self.graph.nodes(data=True):
            ntype = attrs.get("type", "unknown")
            node_types[ntype] = node_types.get(ntype, 0) + 1

        validation = self.validate()
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_type": node_types,
            "is_valid": validation["is_valid"],
            "validation_issues": validation["issues"],
        }


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    builder = CausalDAGBuilder()
    try:
        graph = builder.build_from_yaml()
        print(f"DAG built: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        print(f"Summary: {builder.summary()}")
        print("\n--- DOT output (first 20 lines) ---")
        dot = builder.to_dot()
        for line in dot.split("\n")[:20]:
            print(line)
        print("...")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
