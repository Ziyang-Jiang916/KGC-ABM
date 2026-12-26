from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.utils import ensure_dir, write_text


class Neo4jExporter:
    def __init__(self, graph: PropertyGraph) -> None:
        self.graph = graph

    def export_global(self, out_dir: str | Path) -> dict[str, str]:
        out_path = ensure_dir(out_dir)
        nodes_path = out_path / "nodes.csv"
        rels_path = out_path / "relationships.csv"
        cypher_path = out_path / "import_graph.cypher"
        statements_path = out_path / "graph.cypher"

        with nodes_path.open("w", newline="", encoding="utf-8") as f_nodes:
            writer = csv.DictWriter(
                f_nodes,
                fieldnames=["id:ID", "name", "primary_label", "labels", "properties_json"],
            )
            writer.writeheader()
            for node in self.graph.nodes.values():
                writer.writerow(
                    {
                        "id:ID": node.id,
                        "name": node.properties.get("name", ""),
                        "primary_label": node.labels[0] if node.labels else "Entity",
                        "labels": ";".join(node.labels),
                        "properties_json": json.dumps(node.properties, ensure_ascii=False),
                    }
                )

        with rels_path.open("w", newline="", encoding="utf-8") as f_edges:
            writer = csv.DictWriter(
                f_edges,
                fieldnames=[":START_ID", ":END_ID", ":TYPE", "scope", "owner_agent_id", "properties_json"],
            )
            writer.writeheader()
            for edge in self.graph.edges.values():
                writer.writerow(
                    {
                        ":START_ID": edge.source,
                        ":END_ID": edge.target,
                        ":TYPE": edge.type,
                        "scope": edge.properties.get("scope", "world"),
                        "owner_agent_id": edge.properties.get("owner_agent_id", ""),
                        "properties_json": json.dumps(edge.properties, ensure_ascii=False),
                    }
                )

        write_text(cypher_path, self._build_load_csv_cypher())
        write_text(statements_path, self._build_explicit_cypher())
        write_text(out_path / "README.md", self._build_readme())
        stats_path = out_path / "graph_stats.json"
        audit_path = out_path / "graph_audit.json"
        audit_csv_path = out_path / "graph_audit.csv"
        stats_path.write_text(json.dumps(self.graph.stats(), ensure_ascii=False, indent=2), encoding="utf-8")
        audit = self.build_graph_audit()
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        self._write_audit_csv(audit_csv_path, audit)
        return {
            "nodes_csv": str(nodes_path),
            "relationships_csv": str(rels_path),
            "import_cypher": str(cypher_path),
            "graph_cypher": str(statements_path),
            "graph_stats_json": str(stats_path),
            "graph_audit_json": str(audit_path),
            "graph_audit_csv": str(audit_csv_path),
        }


    def build_graph_audit(self) -> dict[str, Any]:
        """Return lightweight structural and semantic quality checks for the exported graph."""
        stats = self.graph.stats()
        degree = Counter()
        for edge in self.graph.edges.values():
            degree[edge.source] += 1
            degree[edge.target] += 1
        isolated_nodes = [node_id for node_id in self.graph.nodes if degree[node_id] == 0]
        task_nodes = self.graph.find_nodes(label="Task")
        decision_nodes = self.graph.find_nodes(label="DecisionEpisode")
        reflection_nodes = self.graph.find_nodes(label="Reflection")
        decision_without_evidence = []
        for node in decision_nodes:
            adjacent_edges = self.graph.outgoing.get(node.id, set()) | self.graph.incoming.get(node.id, set())
            if not adjacent_edges:
                decision_without_evidence.append(node.id)
        tasks_without_assignee = []
        tasks_without_route = []
        failed_without_reason = []
        for task in task_nodes:
            assigned_edges = self.graph.find_edges(edge_type="ASSIGNED_TO", target=task.id)
            if not assigned_edges and not task.properties.get("assigned_to"):
                tasks_without_assignee.append(task.id)
            route_edges = self.graph.find_edges(edge_type="REQUIRES_ROUTE", source=task.id)
            if not route_edges and task.properties.get("status") in {"in_progress", "completed", "failed"}:
                tasks_without_route.append(task.id)
            if task.properties.get("status") == "failed" and not task.properties.get("failure_reason"):
                failed_without_reason.append(task.id)
        reflection_without_target = []
        for node in reflection_nodes:
            if not node.properties.get("target_id") and not (self.graph.outgoing.get(node.id) or self.graph.incoming.get(node.id)):
                reflection_without_target.append(node.id)
        node_label_counts = stats.get("node_labels", {})
        edge_type_counts = stats.get("edge_types", {})
        warnings: list[str] = []
        node_count = int(stats.get("node_count", 0))
        edge_count = int(stats.get("edge_count", 0))
        if node_count and edge_count / max(1, node_count) > 12:
            warnings.append("edge_density_high_possible_graph_bloat")
        if len(isolated_nodes) > max(5, node_count * 0.1):
            warnings.append("many_isolated_nodes")
        if failed_without_reason:
            warnings.append("failed_tasks_missing_failure_reason")
        if decision_without_evidence:
            warnings.append("decision_episodes_without_graph_evidence")
        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "node_label_counts": dict(node_label_counts),
            "edge_type_counts": dict(edge_type_counts),
            "isolated_node_count": len(isolated_nodes),
            "isolated_node_ids_sample": isolated_nodes[:25],
            "decision_episode_count": len(decision_nodes),
            "decisions_without_evidence_count": len(decision_without_evidence),
            "decisions_without_evidence_sample": decision_without_evidence[:25],
            "task_count": len(task_nodes),
            "tasks_without_assignee_count": len(tasks_without_assignee),
            "tasks_without_assignee_sample": tasks_without_assignee[:25],
            "resolved_tasks_without_route_count": len(tasks_without_route),
            "resolved_tasks_without_route_sample": tasks_without_route[:25],
            "failed_tasks_without_failure_reason_count": len(failed_without_reason),
            "failed_tasks_without_failure_reason_sample": failed_without_reason[:25],
            "reflection_count": len(reflection_nodes),
            "reflection_without_target_count": len(reflection_without_target),
            "reflection_without_target_sample": reflection_without_target[:25],
            "top_degree_nodes": [{"node_id": node_id, "degree": count, "labels": self.graph.nodes[node_id].labels} for node_id, count in degree.most_common(20)],
            "warnings": warnings,
        }

    def _write_audit_csv(self, path: Path, audit: dict[str, Any]) -> None:
        rows: list[dict[str, Any]] = []
        for key, value in audit.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            rows.append({"metric": key, "value": value})
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            writer.writerows(rows)

    def export_subgraph(self, node_ids: list[str], out_dir: str | Path, name: str) -> dict[str, str]:
        out_path = ensure_dir(out_dir) / name
        ensure_dir(out_path)
        records = self.graph.subgraph_records(node_ids)
        Path(out_path / "subgraph.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.export_records(records, out_path)

    def export_records(self, records: dict[str, list[dict[str, Any]]], out_dir: str | Path) -> dict[str, str]:
        out_path = ensure_dir(out_dir)
        nodes_path = out_path / "nodes.csv"
        rels_path = out_path / "relationships.csv"
        with nodes_path.open("w", newline="", encoding="utf-8") as f_nodes:
            writer = csv.DictWriter(
                f_nodes,
                fieldnames=["id:ID", "name", "primary_label", "labels", "properties_json"],
            )
            writer.writeheader()
            for node in records.get("nodes", []):
                writer.writerow(
                    {
                        "id:ID": node["id"],
                        "name": node.get("properties", {}).get("name", ""),
                        "primary_label": node.get("labels", ["Entity"])[0],
                        "labels": ";".join(node.get("labels", [])),
                        "properties_json": json.dumps(node.get("properties", {}), ensure_ascii=False),
                    }
                )
        with rels_path.open("w", newline="", encoding="utf-8") as f_edges:
            writer = csv.DictWriter(
                f_edges,
                fieldnames=[":START_ID", ":END_ID", ":TYPE", "scope", "owner_agent_id", "properties_json"],
            )
            writer.writeheader()
            for edge in records.get("edges", []):
                props = edge.get("properties", {})
                writer.writerow(
                    {
                        ":START_ID": edge["source"],
                        ":END_ID": edge["target"],
                        ":TYPE": edge["type"],
                        "scope": props.get("scope", "world"),
                        "owner_agent_id": props.get("owner_agent_id", ""),
                        "properties_json": json.dumps(props, ensure_ascii=False),
                    }
                )
        return {"nodes_csv": str(nodes_path), "relationships_csv": str(rels_path)}

    def _build_load_csv_cypher(self) -> str:
        return """// Run from the Neo4j Browser with the CSV files placed in Neo4j's import directory.
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
MERGE (n:Entity {id: row.`id:ID`})
SET n.name = row.name,
    n.primary_label = row.primary_label,
    n.labels = split(row.labels, ';'),
    n.properties_json = row.properties_json;

LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (s:Entity {id: row.`:START_ID`})
MATCH (t:Entity {id: row.`:END_ID`})
CALL apoc.create.relationship(s, row.`:TYPE`, {
  scope: row.scope,
  owner_agent_id: row.owner_agent_id,
  properties_json: row.properties_json
}, t) YIELD rel
RETURN count(rel);
"""

    def _build_explicit_cypher(self) -> str:
        lines: list[str] = ["// Autogenerated by KGC-ABM Neo4j exporter"]
        for node in self.graph.nodes.values():
            labels = ":".join(["Entity", *node.labels])
            props = json.dumps({"id": node.id, **node.properties}, ensure_ascii=False)
            lines.append(f"MERGE (n:{labels} {{id: '{node.id}'}}) SET n += {props};")
        for edge in self.graph.edges.values():
            props = json.dumps(edge.properties, ensure_ascii=False)
            lines.append(
                f"MATCH (s {{id: '{edge.source}'}}), (t {{id: '{edge.target}'}}) MERGE (s)-[r:{edge.type}]->(t) SET r += {props};"
            )
        return "\n".join(lines)

    def _build_readme(self) -> str:
        return """# Neo4j export

This directory contains two import styles:

1. `nodes.csv` + `relationships.csv` + `import_graph.cypher` for a CSV-based import path.
2. `graph.cypher` for a direct Cypher import path.
3. `graph_stats.json`, `graph_audit.json`, and `graph_audit.csv` for structural QA before loading.

The world graph and belief overlays are both exported. Overlay edges are marked via `scope='belief'` and `owner_agent_id`.
"""
