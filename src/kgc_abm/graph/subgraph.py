from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta
from typing import Any

from kgc_abm.graph.property_graph import GraphSelection, PropertyGraph
from kgc_abm.graph.visibility import (
    coerce_context,
    edge_visibility_reason,
    node_visibility_reason,
)
from kgc_abm.model.records import EdgeRecord as GraphEdge, NodeRecord as GraphNode
from kgc_abm.utils import clamp, parse_dt


@dataclass
class NodeScore:
    node_id: str
    relevance: float
    importance: float
    recency: float
    trust: float
    task_urgency: float
    coordination_responsibility: float
    final_score: float
    inclusion_reason: str
    pruning_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "relevance": round(self.relevance, 4),
            "importance": round(self.importance, 4),
            "recency": round(self.recency, 4),
            "trust": round(self.trust, 4),
            "task_urgency": round(self.task_urgency, 4),
            "coordination_responsibility": round(self.coordination_responsibility, 4),
            "final_score": round(self.final_score, 4),
            "inclusion_reason": self.inclusion_reason,
            "pruning_reason": self.pruning_reason,
        }


class SubgraphExtractor:
    """Typed graph-state retrieval with multi-day compaction gates.

    The extractor still returns ordinary graph records, but it now treats historical
    DecisionEpisode objects as compact shells unless a drill-down context is present.
    This preserves auditability in node properties while keeping daily decision
    packets from traversing every historical USES_IN_DECISION evidence bundle.
    """

    EDGE_POLICIES: dict[str, set[str] | None] = {
        "ego": {
            "MEMBER_OF", "LIVES_WITH", "PARENT_OF", "PARTNER_OF", "WORKS_AT", "RESPONSIBLE_FOR",
            "BACKUP_FOR", "BELIEVES", "DOUBTS", "TRUSTS", "USES_IN_PLAN", "AWARE_OF", "OBSERVED",
            "ASSIGNED_TO", "PART_OF_PLAN", "BENEFITS", "UPDATES_TRUST", "AFFECTS_BELIEF",
            "VISIBLE_TO", "CONTAINS_CLAIM", "ASSERTS", "REFERS_TO_EVENT", "REFERS_TO_ROUTE", "HAS_CHANNEL",
            "ROUTE_EXPERIENCE", "COORDINATION_LESSON", "SUMMARIZES", "RELATED_TO",
        },
        "claim_support": {
            "CONTAINS_CLAIM", "ASSERTS", "SUPPORTS", "CONFIRMS", "CONTRADICTS", "CORRECTS", "SUPERSEDED_BY", "VISIBLE_TO",
            "BELIEVES", "DOUBTS", "AWARE_OF", "REFERS_TO_EVENT", "REFERS_TO_ROUTE", "FORWARDED_TO",
            "COMMENTS_ON", "REPOSTS", "EVIDENCES", "USES_IN_DECISION", "EVIDENCE_FOR_DECISION", "RELATED_TO",
        },
        "event_impact": {
            "REFERS_TO_EVENT", "REFERS_TO_ROUTE", "AFFECTS", "TRIGGERS_COORDINATION", "RESULTS_IN",
            "RESPONSIBLE_FOR", "REQUIRES_ROUTE", "ASSIGNED_TO", "PART_OF_PLAN", "BENEFITS", "BELIEVES",
            "USES_IN_PLAN", "RELATED_TO", "CONTAINS_CLAIM", "ASSERTS", "SUPPORTS", "CONFIRMS", "CORRECTS", "ROUTE_EXPERIENCE",
        },
        "coordination": {
            "INITIATES", "TARGETS", "BENEFITS", "REASSIGNS", "JUSTIFIES_DELEGATION", "TRIGGERS_COORDINATION",
            "RESULTS_IN", "RELATED_TO", "ASSOCIATED_WITH", "BELIEVES", "USES_IN_PLAN", "RESPONSIBLE_FOR",
            "BACKUP_FOR", "ASSIGNED_TO", "REQUESTED_BY", "REFERENCES_TASK", "REFERENCES_MESSAGE",
            "HAS_COMMITMENT", "COMMITS_TO", "DERIVED_FROM_COORDINATION", "COORDINATION_LESSON", "SUMMARIZES",
        },
        "plan_routine": {
            "PART_OF_PLAN", "USES_IN_PLAN", "SUMMARIZES", "RELATED_TO", "RESPONSIBLE_FOR", "ASSIGNED_TO",
            "ASSOCIATED_WITH", "AFFECTS", "BENEFITS", "REQUIRES_ROUTE", "ROUTE_EXPERIENCE", "REFERS_TO_ROUTE",
            "REFERS_TO_TASK", "REFERENCES_TASK", "REQUESTED_BY", "HAS_COMMITMENT", "COMMITS_TO",
            "DERIVED_FROM_COORDINATION", "COORDINATION_LESSON",
        },
        "belief_revision": {
            "BELIEVES", "DOUBTS", "AWARE_OF", "CONTAINS_CLAIM", "ASSERTS", "CORRECTS", "CONTRADICTS", "SUPERSEDED_BY",
            "SUPPORTS", "CONFIRMS", "TRUSTS", "VISIBLE_TO", "USES_IN_PLAN", "USES_IN_DECISION", "EVIDENCE_FOR_DECISION", "RELATED_TO",
        },
        "maintenance_reflection": {
            "REFLECTS_ON", "AFFECTS_BELIEF", "UPDATES_TRUST", "ROUTE_EXPERIENCE", "COORDINATION_LESSON",
            "SUMMARIZES", "RESULTS_IN", "RELATED_TO", "USES_IN_DECISION", "ASSIGNED_TO", "TRIGGERS_COORDINATION",
        },
        "diffusion": {
            "AWARE_OF", "VISIBLE_TO", "CONTAINS_CLAIM", "ASSERTS", "REFERS_TO_EVENT", "REFERS_TO_ROUTE",
            "BELIEVES", "DOUBTS", "REPOSTS", "FORWARDED_TO", "COMMENTS_ON", "HAS_CHANNEL",
        },
        "broadcast": {
            "AWARE_OF", "VISIBLE_TO", "CONTAINS_CLAIM", "ASSERTS", "REFERS_TO_EVENT", "REFERS_TO_ROUTE",
            "BELIEVES", "DOUBTS", "REPOSTS", "FORWARDED_TO", "COMMENTS_ON", "HAS_CHANNEL",
        },
        "community_diffusion": {
            "AWARE_OF", "VISIBLE_TO", "CONTAINS_CLAIM", "ASSERTS", "REFERS_TO_EVENT", "REFERS_TO_ROUTE",
            "BELIEVES", "DOUBTS", "REPOSTS", "FORWARDED_TO", "COMMENTS_ON", "HAS_CHANNEL",
        },
        "developer_audit": None,
    }

    DEVELOPER_ONLY_TYPES = {"developer_audit", "maintenance_reflection"}
    EVIDENCE_EDGE_TYPES = {"USES_IN_DECISION", "EVIDENCE_FOR_DECISION"}
    OLD_REFLECTION_EDGE_TYPES = {"REFLECTS_ON", "SUMMARIZES", "RESULTS_IN", "USES_IN_DECISION"}
    SHELL_SAFE_EDGE_TYPES = {"INITIATES", "RELATED_TO", "UPDATES_BELIEF", "AWARE_OF", "SUMMARIZES", "ROUTE_EXPERIENCE", "COORDINATION_LESSON", "ASSIGNED_TO", "REQUESTED_BY", "TARGETS", "BENEFITS", "COMMITS_TO", "DERIVED_FROM_COORDINATION", "REFERENCES_TASK", "REFERENCES_MESSAGE", "HAS_COMMITMENT"}

    LABEL_PRIORITY = [
        "DecisionEpisode", "CoordinationEpisode", "HandoffEpisode", "TaskAssignment", "PlanCommitment",
        "CoordinationPlanShell", "RouteExperience", "TaskPattern",
        "CoordinationPattern", "RiskPattern", "RouteReliabilityBelief", "AgentAvailabilityBelief", "KnowledgeClaim",
        "InformationItem", "Event", "Task", "Route", "PlanSnapshot", "ReflectionEpisode", "Reflection", "Habit",
        "Responsibility", "Obligation", "Agent", "Facility", "CommunicationChannel",
    ]

    def __init__(self, graph: PropertyGraph, retrieval_control: Any | None = None) -> None:
        self.graph = graph
        self.retrieval_control = retrieval_control

    def extract_typed_subgraph(
        self,
        subgraph_type: str,
        seed_node_ids: list[str],
        node_budget: int = 40,
        edge_budget: int = 80,
        max_hops: int = 2,
        retrieval_context: dict[str, Any] | None = None,
        core_anchor_node_ids: list[str] | None = None,
        enable_evidence_drilldown: bool | None = None,
    ) -> dict[str, Any]:
        context = dict(retrieval_context or {})
        context.setdefault("subgraph_type", subgraph_type)
        core_anchor_node_ids = [nid for nid in (core_anchor_node_ids or []) if nid in self.graph.nodes]
        clean_seeds = [node_id for node_id in seed_node_ids if node_id in self.graph.nodes]
        if not clean_seeds:
            clean_seeds = seed_node_ids[:1] if seed_node_ids else []
        clean_seeds = list(dict.fromkeys(clean_seeds + [nid for nid in core_anchor_node_ids if nid not in clean_seeds]))

        allow_drilldown, drilldown_reasons = self._drilldown_allowed(subgraph_type, context, explicit=enable_evidence_drilldown)
        allowed = self.EDGE_POLICIES.get(subgraph_type)
        diagnostics: dict[str, Any] = {
            "traversal_gating_reasons": Counter(),
            "visibility_filtered_nodes": [],
            "visibility_filtered_edges": [],
            "decision_episode_shell_ids": set(),
            "decision_episode_drilldown_ids": set(),
            "evidence_drilldown_reasons": Counter(drilldown_reasons),
        }
        selection = self._policy_bfs_selection(
            clean_seeds,
            subgraph_type=subgraph_type,
            max_hops=max_hops,
            allowed_edge_types=allowed,
            context=context,
            allow_drilldown=allow_drilldown,
            diagnostics=diagnostics,
        )
        if not selection.node_ids and clean_seeds:
            selection = GraphSelection(node_ids=clean_seeds, edge_ids=[])
        filtered_selection, tier_diag = self._apply_tiering_filter(
            selection, clean_seeds, set(core_anchor_node_ids), context, subgraph_type, allow_drilldown
        )
        if tier_diag.get("visibility_filtered_nodes"):
            diagnostics.setdefault("visibility_filtered_nodes", []).extend(tier_diag.get("visibility_filtered_nodes", []))
        diagnostics.update({k: v for k, v in tier_diag.items() if k != "visibility_filtered_nodes"})
        score_map = {
            score.node_id: score
            for score in self._score_candidates(
                filtered_selection.node_ids, clean_seeds, subgraph_type, max_hops=max_hops, context=context
            )
        }
        selected_nodes, pruned_nodes, quota_diag = self._select_with_quota(
            filtered_selection.node_ids,
            clean_seeds,
            set(core_anchor_node_ids),
            score_map,
            subgraph_type,
            node_budget,
        )
        diagnostics.update(quota_diag)
        selected_set = set(selected_nodes)
        candidate_edges = [eid for eid in filtered_selection.edge_ids if eid in self.graph.edges]
        scored_edges = sorted(
            candidate_edges,
            key=lambda eid: (
                (score_map.get(self.graph.edges[eid].source).final_score if self.graph.edges[eid].source in score_map else 0.0)
                + (score_map.get(self.graph.edges[eid].target).final_score if self.graph.edges[eid].target in score_map else 0.0),
                self.graph.edges[eid].type in (self.EDGE_POLICIES.get(subgraph_type) or set()),
            ),
            reverse=True,
        )
        selected_edges = []
        for eid in scored_edges:
            edge = self.graph.edges[eid]
            if edge.source not in selected_set or edge.target not in selected_set:
                continue
            ok, reason = self._visibility_edge_allowed(edge, context)
            if not ok:
                diagnostics.setdefault("visibility_filtered_edges", []).append({"edge_id": eid, "reason": reason, "source": edge.source, "target": edge.target, "subgraph_type": subgraph_type})
                continue
            selected_edges.append(eid)
            if len(selected_edges) >= edge_budget:
                break
        for nid in selected_nodes:
            if nid in score_map:
                if nid in clean_seeds:
                    score_map[nid].inclusion_reason = f"required seed for {subgraph_type}"
                elif nid in core_anchor_node_ids:
                    score_map[nid].inclusion_reason = f"protected core anchor for {subgraph_type}"
                elif self._is_decision_episode(self.graph.nodes[nid]) and not allow_drilldown:
                    score_map[nid].inclusion_reason = f"DecisionEpisode shell retained for {subgraph_type}"
                else:
                    score_map[nid].inclusion_reason = f"high final score for {subgraph_type}"
        for nid in pruned_nodes:
            if nid in score_map and not score_map[nid].pruning_reason:
                score_map[nid].pruning_reason = f"budget/quota {node_budget} exceeded; lower score than retained evidence"
        records = self._sanitized_records(selected_nodes, selected_edges, subgraph_type, allow_drilldown)
        scores = [score_map[nid].to_dict() for nid in selected_nodes if nid in score_map]
        pruned = [score_map[nid].to_dict() for nid in pruned_nodes if nid in score_map]
        score_summary = {
            "max_final_score": round(max([s["final_score"] for s in scores] or [0.0]), 4),
            "min_final_score": round(min([s["final_score"] for s in scores] or [0.0]), 4),
            "avg_final_score": round(sum(s["final_score"] for s in scores) / max(1, len(scores)), 4),
        }
        retained_core = sorted([nid for nid in core_anchor_node_ids if nid in selected_set])
        pruned_core = sorted([nid for nid in core_anchor_node_ids if nid not in selected_set])
        if pruned_core:
            diagnostics.setdefault("traversal_gating_reasons", Counter())["core_anchor_pruned_unexpected"] += len(pruned_core)
        candidate_by_label = self._label_counts(filtered_selection.node_ids)
        selected_by_label = self._label_counts(selected_nodes)
        pruned_by_label = self._label_counts(pruned_nodes)
        result = {
            "subgraph_type": subgraph_type,
            "seed_node_ids": clean_seeds,
            "selected_node_ids": selected_nodes,
            "selected_edge_ids": selected_edges,
            "candidate_node_count": len(filtered_selection.node_ids),
            "candidate_edge_count": len(filtered_selection.edge_ids),
            "raw_candidate_node_count": len(selection.node_ids),
            "raw_candidate_edge_count": len(selection.edge_ids),
            "node_budget": node_budget,
            "edge_budget": edge_budget,
            "selected_node_count": len(selected_nodes),
            "selected_edge_count": len(selected_edges),
            "score_summary": score_summary,
            "included_reasons": {s["node_id"]: s["inclusion_reason"] for s in scores},
            "pruned_reasons": {s["node_id"]: s["pruning_reason"] for s in pruned if s["pruning_reason"]},
            "node_scores": scores,
            "records": records,
            "compact_summary": self._summary(records, subgraph_type),
            "core_anchor_node_ids": sorted(core_anchor_node_ids),
            "retained_core_anchor_node_ids": retained_core,
            "pruned_core_anchor_node_ids": pruned_core,
            "core_anchor_retention_rate": round(len(retained_core) / max(1, len(core_anchor_node_ids)), 4),
            "candidate_by_label": candidate_by_label,
            "retained_by_label": selected_by_label,
            "pruned_by_label": pruned_by_label,
            "budget_hit_by_label": {label: count for label, count in pruned_by_label.items() if count > 0},
            "quota_hit_by_label": diagnostics.get("quota_hit_by_label", {}),
            "decision_episode_shell_ids": sorted(diagnostics.get("decision_episode_shell_ids", set())),
            "decision_episode_drilldown_ids": sorted(diagnostics.get("decision_episode_drilldown_ids", set())),
            "decision_episode_shell_count_used": len(diagnostics.get("decision_episode_shell_ids", set())),
            "decision_episode_evidence_drilldown_count": len(diagnostics.get("decision_episode_drilldown_ids", set())),
            "evidence_drilldown_reasons": dict(diagnostics.get("evidence_drilldown_reasons", Counter())),
            "traversal_gating_reasons": dict(diagnostics.get("traversal_gating_reasons", Counter())),
            "visibility_filtered_nodes": list(diagnostics.get("visibility_filtered_nodes", [])),
            "visibility_filtered_edges": list(diagnostics.get("visibility_filtered_edges", [])),
            "event_tier_counts": diagnostics.get("event_tier_counts", {}),
            "claim_tier_counts": diagnostics.get("claim_tier_counts", {}),
            "expired_event_filtered_count": int(diagnostics.get("expired_event_filtered_count", 0)),
            "background_claim_filtered_count": int(diagnostics.get("background_claim_filtered_count", 0)),
        }
        return result

    def _policy_bfs_selection(
        self,
        seed_node_ids: list[str],
        subgraph_type: str,
        max_hops: int = 2,
        allowed_edge_types: set[str] | None = None,
        context: dict[str, Any] | None = None,
        allow_drilldown: bool = False,
        diagnostics: dict[str, Any] | None = None,
    ) -> GraphSelection:
        context = context or {}
        diagnostics = diagnostics or {"traversal_gating_reasons": Counter(), "visibility_filtered_nodes": [], "visibility_filtered_edges": [], "decision_episode_shell_ids": set(), "decision_episode_drilldown_ids": set()}
        diffusion_types = {"diffusion", "broadcast", "community_diffusion"}
        channel_terminal_types = {"ego", "plan_routine", "belief_revision", "coordination"}
        channel_content_labels = {"InformationItem", "KnowledgeClaim", "Event", "MessageEpisode", "PublicPost", "DirectMessage", "Repost", "Reply"}
        visited_nodes: set[str] = set()
        visited_edges: set[str] = set()
        enqueued: set[str] = set()
        shell_counts: Counter[str] = Counter()
        queue = deque((seed, 0) for seed in seed_node_ids if seed in self.graph.nodes)
        enqueued.update(seed for seed in seed_node_ids if seed in self.graph.nodes)
        while queue:
            node_id, depth = queue.popleft()
            if node_id in visited_nodes:
                continue
            visited_nodes.add(node_id)
            node = self.graph.nodes.get(node_id)
            if not node:
                continue
            ok_node, node_reason = self._visibility_node_allowed(node, context)
            if not ok_node:
                diagnostics.setdefault("visibility_filtered_nodes", []).append({"node_id": node_id, "reason": node_reason, "subgraph_type": subgraph_type, "stage": "bfs_visit"})
                diagnostics["traversal_gating_reasons"][node_reason] += 1
                continue
            if depth >= max_hops:
                continue
            for edge, neighbor in self.graph.neighbors(node_id, allowed_edge_types, direction="both"):
                current_is_channel = "CommunicationChannel" in node.labels
                neighbor_is_channel = "CommunicationChannel" in neighbor.labels
                neighbor_is_agent = "Agent" in neighbor.labels
                neighbor_is_channel_content = bool(channel_content_labels.intersection(neighbor.labels))
                if subgraph_type in channel_terminal_types and current_is_channel:
                    if neighbor_is_agent or neighbor_is_channel:
                        continue
                    if not neighbor_is_channel_content:
                        continue
                if subgraph_type not in diffusion_types and current_is_channel and neighbor_is_agent:
                    continue
                ok_neighbor, neighbor_reason = self._visibility_node_allowed(neighbor, context)
                if not ok_neighbor:
                    diagnostics.setdefault("visibility_filtered_nodes", []).append({"node_id": neighbor.id, "reason": neighbor_reason, "subgraph_type": subgraph_type, "stage": "bfs_neighbor"})
                    diagnostics["traversal_gating_reasons"][neighbor_reason] += 1
                    continue
                ok_visible_edge, visible_edge_reason = self._visibility_edge_allowed(edge, context)
                if not ok_visible_edge:
                    diagnostics.setdefault("visibility_filtered_edges", []).append({"edge_id": edge.id, "reason": visible_edge_reason, "source": edge.source, "target": edge.target, "subgraph_type": subgraph_type, "stage": "bfs_edge"})
                    diagnostics["traversal_gating_reasons"][visible_edge_reason] += 1
                    continue
                allowed, reason = self._edge_passes_gating(
                    current_id=node_id,
                    current=node,
                    edge=edge,
                    neighbor=neighbor,
                    subgraph_type=subgraph_type,
                    context=context,
                    allow_drilldown=allow_drilldown,
                    shell_counts=shell_counts,
                )
                if not allowed:
                    diagnostics["traversal_gating_reasons"][reason] += 1
                    continue
                visited_edges.add(edge.id)
                if self._is_decision_episode(neighbor):
                    if allow_drilldown:
                        diagnostics["decision_episode_drilldown_ids"].add(neighbor.id)
                    else:
                        diagnostics["decision_episode_shell_ids"].add(neighbor.id)
                if neighbor.id in visited_nodes or neighbor.id in enqueued:
                    continue
                queue.append((neighbor.id, depth + 1))
                enqueued.add(neighbor.id)
        return GraphSelection(node_ids=sorted(visited_nodes), edge_ids=sorted(visited_edges))

    def _visibility_node_allowed(self, node: GraphNode, context: dict[str, Any]) -> tuple[bool, str]:
        # Event-impact has its own packet-local compaction/audit logic. Keep its raw
        # candidate pool intact so RC1.7 event-impact excluded-node audits remain
        # meaningful; LLM prompt sanitization still filters private prompt evidence.
        if str(context.get("subgraph_type") or "") == "event_impact":
            return True, "allowed_event_impact_packet_local_filter"
        agent_id = str(context.get("agent_id") or "")
        if not agent_id:
            return True, "allowed_no_agent_context"
        return node_visibility_reason(node, agent_id, context)

    def _visibility_edge_allowed(self, edge: GraphEdge, context: dict[str, Any]) -> tuple[bool, str]:
        if str(context.get("subgraph_type") or "") == "event_impact":
            return True, "allowed_event_impact_packet_local_filter"
        agent_id = str(context.get("agent_id") or "")
        if not agent_id:
            return True, "allowed_no_agent_context"
        return edge_visibility_reason(edge, self.graph.nodes.get(edge.source), self.graph.nodes.get(edge.target), agent_id, context)

    def _edge_passes_gating(
        self,
        current_id: str,
        current: GraphNode,
        edge: GraphEdge,
        neighbor: GraphNode,
        subgraph_type: str,
        context: dict[str, Any],
        allow_drilldown: bool,
        shell_counts: Counter[str],
    ) -> tuple[bool, str]:
        if subgraph_type in self.DEVELOPER_ONLY_TYPES or allow_drilldown or not self._rc_enabled("enable_active_traversal_gating", True):
            return True, "allowed_drilldown_or_audit"
        if self._is_decision_episode(current) and self._is_old_episode(current, context):
            if edge.type in self.EVIDENCE_EDGE_TYPES or edge.type == "UPDATES_BELIEF":
                return False, "blocked_old_episode_evidence_expansion"
            if edge.type not in self.SHELL_SAFE_EDGE_TYPES:
                return False, "blocked_old_episode_reverse_expansion"
        if self._is_decision_episode(neighbor):
            if edge.type in self.EVIDENCE_EDGE_TYPES and edge.source == neighbor.id:
                return False, "blocked_reverse_uses_from_old_episode"
            if self._is_old_episode(neighbor, context):
                bucket, cap = self._episode_shell_bucket_and_cap(neighbor, context)
                if shell_counts[bucket] >= cap:
                    return False, f"decision_episode_shell_cap_{bucket}"
                shell_counts[bucket] += 1
        if ("Reflection" in current.labels or "ReflectionEpisode" in current.labels) and self._is_old_reflection(current, context):
            if edge.type in self.OLD_REFLECTION_EDGE_TYPES:
                return False, "blocked_old_reflection_expansion"
        if edge.properties.get("default_traversable") is False:
            if self._is_decision_episode(neighbor) or self._is_decision_episode(current):
                return True, "allowed_episode_shell_edge"
            return False, "blocked_non_default_traversable_edge"
        return True, "allowed"

    def _apply_tiering_filter(
        self,
        selection: GraphSelection,
        seeds: list[str],
        core_anchors: set[str],
        context: dict[str, Any],
        subgraph_type: str,
        allow_drilldown: bool,
    ) -> tuple[GraphSelection, dict[str, Any]]:
        if subgraph_type in self.DEVELOPER_ONLY_TYPES or allow_drilldown or not self._rc_enabled("enable_event_claim_tiering", True):
            return selection, {"event_tier_counts": {}, "claim_tier_counts": {}}
        seed_set = set(seeds) | core_anchors
        keep: set[str] = set()
        event_counts: Counter[str] = Counter()
        claim_counts: Counter[str] = Counter()
        expired_event_filtered = 0
        background_claim_filtered = 0
        visibility_filtered_nodes: list[dict[str, str]] = []
        for nid in selection.node_ids:
            node = self.graph.nodes.get(nid)
            if not node:
                continue
            ok_visible, visible_reason = self._visibility_node_allowed(node, context)
            if not ok_visible and nid not in seed_set:
                visibility_filtered_nodes.append({"node_id": nid, "reason": visible_reason, "subgraph_type": subgraph_type, "stage": "tiering"})
                continue
            if nid in seed_set:
                keep.add(nid)
                continue
            if self._is_decision_episode(node):
                keep.add(nid)
                continue
            primary = self._primary_label(node.labels)
            if primary == "Event":
                tier = self._event_tier(node, context)
                event_counts[tier] += 1
                if tier in {"active_event", "near_future_event"} or nid in set(context.get("related_event_ids", [])):
                    keep.add(nid)
                else:
                    expired_event_filtered += 1
                continue
            if primary == "KnowledgeClaim":
                tier = self._claim_tier(node, context)
                claim_counts[tier] += 1
                if tier in {"active_claim", "near_future_claim", "disputed_claim", "corrected_claim"} or nid in set(context.get("related_claim_ids", [])):
                    keep.add(nid)
                else:
                    background_claim_filtered += 1
                continue
            if primary in {"Reflection", "ReflectionEpisode"}:
                tier = self._reflection_tier(node, context)
                if tier in {"current_day_reflection", "same_route_or_task_reflection"}:
                    keep.add(nid)
                continue
            keep.add(nid)
        edges = [eid for eid in selection.edge_ids if eid in self.graph.edges and self.graph.edges[eid].source in keep and self.graph.edges[eid].target in keep]
        return GraphSelection(node_ids=sorted(keep), edge_ids=sorted(edges)), {
            "event_tier_counts": dict(event_counts),
            "claim_tier_counts": dict(claim_counts),
            "expired_event_filtered_count": expired_event_filtered,
            "background_claim_filtered_count": background_claim_filtered,
            "visibility_filtered_nodes": visibility_filtered_nodes,
        }

    def _select_with_quota(
        self,
        candidate_nodes: list[str],
        seeds: list[str],
        core_anchors: set[str],
        score_map: dict[str, NodeScore],
        subgraph_type: str,
        node_budget: int,
    ) -> tuple[list[str], list[str], dict[str, Any]]:
        seed_set = set(seeds)
        protected = set(core_anchors) | seed_set
        candidate_nodes = sorted(set(candidate_nodes), key=lambda nid: score_map.get(nid, NodeScore(nid,0,0,0,0,0,0,0,"")).final_score, reverse=True)
        selected: list[str] = []
        pruned: list[str] = []
        quota_hits: Counter[str] = Counter()
        retained_label_counts: Counter[str] = Counter()
        quota_profile = self._quota_profile(subgraph_type)
        quota_enabled = bool(quota_profile) and self._rc_enabled("enable_per_label_quota", True) and bool(self._rc_dict("quota").get("use_per_label_quota", True))
        for nid in candidate_nodes:
            node = self.graph.nodes.get(nid)
            if not node:
                continue
            label = self._primary_label(node.labels)
            is_protected = nid in protected
            if is_protected:
                selected.append(nid)
                retained_label_counts[label] += 1
                continue
            if quota_enabled and label in quota_profile and retained_label_counts[label] >= int(quota_profile[label]):
                pruned.append(nid)
                quota_hits[label] += 1
                if nid in score_map:
                    score_map[nid].pruning_reason = f"per-label quota for {label} reached in {subgraph_type}"
                continue
            selected.append(nid)
            retained_label_counts[label] += 1
        if len(selected) > max(1, node_budget):
            protected_selected = [nid for nid in selected if nid in protected]
            optional_selected = [nid for nid in selected if nid not in protected]
            room = max(0, max(1, node_budget) - len(protected_selected))
            kept_optional = optional_selected[:room]
            budget_pruned = optional_selected[room:]
            for nid in budget_pruned:
                if nid in score_map:
                    score_map[nid].pruning_reason = f"node budget {node_budget} exceeded after protected anchors"
            pruned.extend(budget_pruned)
            selected = protected_selected + kept_optional
        selected = list(dict.fromkeys(selected))
        pruned = [nid for nid in dict.fromkeys(pruned) if nid not in set(selected)]
        return selected, pruned, {"quota_hit_by_label": dict(quota_hits)}

    def _score_candidates(
        self,
        node_ids: list[str],
        seed_ids: list[str],
        subgraph_type: str,
        max_hops: int = 2,
        context: dict[str, Any] | None = None,
    ) -> list[NodeScore]:
        context = context or {}
        scores: list[NodeScore] = []
        seed_set = set(seed_ids)
        type_weights = {
            "Agent": 0.65,
            "KnowledgeClaim": 0.95,
            "InformationItem": 0.75,
            "Event": 0.9,
            "Route": 0.75,
            "Facility": 0.65,
            "Task": 0.85,
            "CoordinationEpisode": 0.9,
            "HandoffEpisode": 0.9,
            "DecisionEpisode": 0.7,
            "Reflection": 0.55,
            "ReflectionEpisode": 0.45,
            "Habit": 0.65,
            "RouteExperience": 0.9,
            "TaskPattern": 0.85,
            "CoordinationPattern": 0.85,
            "RiskPattern": 0.85,
            "TrustPattern": 0.75,
            "Responsibility": 0.8,
            "Obligation": 0.8,
            "RouteReliabilityBelief": 0.9,
            "AgentAvailabilityBelief": 0.9,
        }
        distances = self._multi_source_distances(seed_ids, max_hops=max_hops)
        for node_id in node_ids:
            node = self.graph.nodes.get(node_id)
            if not node:
                continue
            hops = distances.get(node_id, 99)
            relevance = 1.0 if node_id in seed_set else (1.0 / (1.0 + hops) if hops < 99 else 0.1)
            primary = self._primary_label(node.labels)
            importance = max([type_weights.get(label, 0.35) for label in node.labels] or [0.35])
            if primary == "DecisionEpisode":
                if self._is_old_episode(node, context):
                    importance = min(importance, 0.62)
                    if self._episode_matches_context(node, context):
                        importance = 0.76
                    if self._episode_failure_or_special(node):
                        importance = 0.82
            if primary in {"Reflection", "ReflectionEpisode"} and self._is_old_reflection(node, context):
                importance = min(importance, 0.45)
            if primary == "Event" and self._event_tier(node, context) in {"expired_event", "background_event"}:
                importance = min(importance, 0.4)
            recency = 1.0 if any(k in node.properties for k in ["created_at", "last_updated_at", "starts_at", "timestamp", "time"]) else 0.45
            if node.properties.get("archived_for_default_traversal") and subgraph_type not in self.DEVELOPER_ONLY_TYPES:
                recency = min(recency, 0.35)
            trust = clamp(float(node.properties.get("source_reliability", node.properties.get("confidence", 0.5)) or 0.5))
            task_urgency = clamp(float(node.properties.get("priority_level", 0) or 0) / 10.0 + float(node.properties.get("deadline_rigidity", 0.0) or 0.0) * 0.4 + float(node.properties.get("failure_cost", 0.0) or 0.0) * 0.2)
            coordination = clamp(float(node.properties.get("criticality", 0.0) or 0.0) + float(node.properties.get("obligation_strength", 0.0) or 0.0) * 0.4 + float(node.properties.get("delegation_feasibility", 0.0) or 0.0) * 0.3)
            final = clamp(0.30 * relevance + 0.20 * importance + 0.15 * recency + 0.15 * trust + 0.10 * task_urgency + 0.10 * coordination)
            scores.append(NodeScore(node_id, relevance, importance, recency, trust, task_urgency, coordination, final, f"candidate in {subgraph_type}"))
        scores.sort(key=lambda s: s.final_score, reverse=True)
        return scores

    def _multi_source_distances(self, seed_ids: list[str], max_hops: int = 3) -> dict[str, int]:
        queue = deque()
        distances: dict[str, int] = {}
        for seed in seed_ids:
            if seed in self.graph.nodes and seed not in distances:
                distances[seed] = 0
                queue.append(seed)
        while queue:
            node_id = queue.popleft()
            depth = distances[node_id]
            if depth >= max_hops:
                continue
            for _edge, neighbor in self.graph.neighbors(node_id, direction="both"):
                if neighbor.id in distances:
                    continue
                distances[neighbor.id] = depth + 1
                queue.append(neighbor.id)
        return distances

    def _drilldown_allowed(self, subgraph_type: str, context: dict[str, Any], explicit: bool | None = None) -> tuple[bool, list[str]]:
        if explicit is True:
            return True, ["explicit_enable_evidence_drilldown"]
        if not self._rc_enabled("enable_conditional_evidence_drilldown", True):
            return False, []
        reasons: list[str] = []
        drill_cfg = self._rc_dict("drilldown")
        if subgraph_type == "developer_audit" and drill_cfg.get("allow_for_developer_audit", True):
            reasons.append("developer_audit")
        if context.get("interview_intent") in {"why", "evidence", "audit"} and drill_cfg.get("allow_for_interview_why", True):
            reasons.append("interview_why_or_evidence")
        if context.get("enable_evidence_drilldown"):
            reasons.append("context_enable_evidence_drilldown")
        if drill_cfg.get("allow_for_high_risk_decision", True):
            try:
                margin = float(context.get("deadline_margin_minutes"))
                safety = float(context.get("safety_buffer_minutes", context.get("safety_buffer", 10)) or 10)
                multiplier = float(drill_cfg.get("high_risk_deadline_margin_multiplier", 2.0))
                if margin <= safety * multiplier:
                    reasons.append("high_risk_deadline_margin")
            except (TypeError, ValueError):
                pass
        return bool(reasons), reasons

    def _episode_shell_bucket_and_cap(self, episode: GraphNode, context: dict[str, Any]) -> tuple[str, int]:
        if self._episode_failure_or_special(episode):
            return "failure_or_late", int(self._rc_attr("max_failure_episode_shells", 5))
        if self._episode_same_route(episode, context):
            return "same_route", int(self._rc_attr("max_same_route_episode_shells", 3))
        if self._episode_same_task_or_beneficiary(episode, context):
            return "same_task", int(self._rc_attr("max_same_task_episode_shells", 3))
        return "recent", int(self._rc_attr("max_recent_decision_episode_shells", 3))

    def _is_decision_episode(self, node: GraphNode | None) -> bool:
        return bool(node and "DecisionEpisode" in node.labels)

    def _is_old_episode(self, node: GraphNode, context: dict[str, Any]) -> bool:
        if not self._is_decision_episode(node):
            return False
        props = node.properties
        current_day = context.get("current_day")
        day = props.get("day") or props.get("episode_shell", {}).get("day")
        try:
            if current_day is not None and day is not None and int(day) < int(current_day):
                return True
        except (TypeError, ValueError):
            pass
        current_time = context.get("current_time") or context.get("now_iso")
        episode_time = props.get("time") or props.get("timestamp") or props.get("created_at") or props.get("episode_shell", {}).get("time")
        if current_time and episode_time:
            try:
                age_hours = (parse_dt(str(current_time)) - parse_dt(str(episode_time))).total_seconds() / 3600.0
                return age_hours > float(self._rc_attr("old_episode_age_hours", 12))
            except Exception:
                return bool(props.get("archived_for_default_traversal"))
        return bool(props.get("archived_for_default_traversal"))

    def _episode_failure_or_special(self, node: GraphNode) -> bool:
        props = node.properties
        shell = props.get("episode_shell", {}) if isinstance(props.get("episode_shell"), dict) else {}
        return any(bool(props.get(k) or shell.get(k)) for k in ["deadline_missed", "fallback_used", "invalid_decision", "handoff_committed", "coordination_handoff"]) or str(props.get("outcome") or shell.get("outcome") or "").lower() in {"failed", "late", "fallback"}

    def _episode_same_route(self, node: GraphNode, context: dict[str, Any]) -> bool:
        routes = set(context.get("selected_route_ids", []) or context.get("route_ids", []) or [])
        shell = node.properties.get("episode_shell", {}) if isinstance(node.properties.get("episode_shell"), dict) else {}
        ep_routes = set(node.properties.get("selected_route_ids", []) or shell.get("selected_route_ids", []) or node.properties.get("route_ids", []) or [])
        return bool(routes and ep_routes and routes.intersection(ep_routes))

    def _episode_same_task_or_beneficiary(self, node: GraphNode, context: dict[str, Any]) -> bool:
        shell = node.properties.get("episode_shell", {}) if isinstance(node.properties.get("episode_shell"), dict) else {}
        task_type = context.get("task_type")
        beneficiary = context.get("beneficiary_id")
        active_task_id = context.get("active_task_id")
        return bool(
            (task_type and task_type == (node.properties.get("task_type") or shell.get("task_type")))
            or (beneficiary and beneficiary == (node.properties.get("beneficiary_id") or shell.get("beneficiary_id")))
            or (active_task_id and active_task_id == (node.properties.get("active_task_id") or shell.get("active_task_id")))
        )

    def _episode_matches_context(self, node: GraphNode, context: dict[str, Any]) -> bool:
        shell = node.properties.get("episode_shell", {}) if isinstance(node.properties.get("episode_shell"), dict) else {}
        context_claims = set(context.get("related_claim_ids", []) or [])
        context_events = set(context.get("related_event_ids", []) or [])
        ep_claims = set(node.properties.get("related_claim_ids", []) or shell.get("related_claim_ids", []) or [])
        ep_events = set(node.properties.get("related_event_ids", []) or shell.get("related_event_ids", []) or [])
        return self._episode_same_route(node, context) or self._episode_same_task_or_beneficiary(node, context) or bool(context_claims & ep_claims) or bool(context_events & ep_events)

    def _is_old_reflection(self, node: GraphNode, context: dict[str, Any]) -> bool:
        if "Reflection" not in node.labels and "ReflectionEpisode" not in node.labels:
            return False
        tier = node.properties.get("retrieval_tier")
        if tier == "old_reflection":
            return True
        current_day = context.get("current_day")
        day = node.properties.get("day")
        try:
            return current_day is not None and day is not None and int(day) < int(current_day)
        except (TypeError, ValueError):
            return False

    def _event_tier(self, node: GraphNode, context: dict[str, Any]) -> str:
        tier = node.properties.get("retrieval_tier")
        if tier:
            return str(tier)
        now = context.get("current_time") or context.get("now_iso")
        if node.properties.get("active") is True:
            return "active_event"
        if now:
            try:
                now_dt = parse_dt(str(now))
                start = node.properties.get("starts_at") or node.properties.get("start_at") or node.properties.get("timestamp") or node.properties.get("created_at")
                end = node.properties.get("ends_at") or node.properties.get("end_at")
                if start:
                    start_dt = parse_dt(str(start))
                    near_hours = float(self._rc_dict("event_tiering").get("near_future_hours", 8))
                    if start_dt <= now_dt <= (parse_dt(str(end)) if end else start_dt + timedelta(hours=near_hours)):
                        return "active_event"
                    if now_dt < start_dt <= now_dt + timedelta(hours=near_hours):
                        return "near_future_event"
                    if end and parse_dt(str(end)) < now_dt:
                        return "expired_event"
            except Exception:
                pass
        if node.properties.get("status") in {"expired", "completed", "inactive"}:
            return "expired_event"
        return "background_event"

    def _claim_tier(self, node: GraphNode, context: dict[str, Any]) -> str:
        tier = node.properties.get("retrieval_tier")
        if tier:
            return str(tier)
        status = str(node.properties.get("status", "")).lower()
        if status in {"disputed"} or node.properties.get("disputed"):
            return "disputed_claim"
        if status in {"corrected", "superseded"}:
            return f"{status}_claim"
        now = context.get("current_time") or context.get("now_iso")
        valid_until = node.properties.get("valid_until") or node.properties.get("ends_at")
        if now and valid_until:
            try:
                if parse_dt(str(valid_until)) < parse_dt(str(now)):
                    return "expired_claim"
            except Exception:
                pass
        return "active_claim" if status not in {"background", "expired"} else f"{status}_claim"

    def _reflection_tier(self, node: GraphNode, context: dict[str, Any]) -> str:
        tier = node.properties.get("retrieval_tier")
        if tier:
            return str(tier)
        current_day = context.get("current_day")
        day = node.properties.get("day")
        try:
            if current_day is not None and day is not None and int(day) == int(current_day):
                return "current_day_reflection"
        except (TypeError, ValueError):
            pass
        text = " ".join(str(node.properties.get(k, "")) for k in ["summary", "text", "reasoning", "name"])
        for route_id in context.get("selected_route_ids", []) or context.get("route_ids", []) or []:
            if route_id and str(route_id) in text:
                return "same_route_or_task_reflection"
        if context.get("task_type") and str(context["task_type"]) in text:
            return "same_route_or_task_reflection"
        return "old_reflection"

    def _sanitized_records(self, selected_nodes: list[str], selected_edges: list[str], subgraph_type: str, allow_drilldown: bool) -> dict[str, list[dict[str, Any]]]:
        records = self.graph.subgraph_records(selected_nodes, selected_edges)
        if subgraph_type in self.DEVELOPER_ONLY_TYPES or allow_drilldown:
            return records
        hidden_keys = {
            "used_node_ids", "used_edge_ids", "supporting_evidence_node_ids", "supporting_evidence_edge_ids",
            "full_evidence_node_ids", "full_evidence_edge_ids", "evidence_facts", "candidate_actions", "rejected_actions",
        }
        sanitized_nodes: list[dict[str, Any]] = []
        for node in records.get("nodes", []):
            labels = set(node.get("labels", []))
            if "DecisionEpisode" not in labels:
                sanitized_nodes.append(node)
                continue
            props = dict(node.get("properties", {}))
            shell = props.get("episode_shell") if isinstance(props.get("episode_shell"), dict) else {}
            compact_props = dict(shell)
            for key in ["decision_id", "agent_id", "day", "round", "time", "decision_type", "selected_action", "outcome", "result", "completed_on_time", "deadline_missed", "fallback_used", "invalid_decision", "short_rationale", "evidence_detail_available", "default_traversable", "evidence_default_traversable", "archived_for_default_traversal"]:
                if key in props and key not in compact_props:
                    compact_props[key] = props[key]
            compact_props.setdefault("episode_shell", shell)
            compact_props.setdefault("evidence_detail_available", props.get("evidence_detail_available", True))
            compact_props.setdefault("evidence_default_traversable", False)
            for key in list(compact_props.keys()):
                if key in hidden_keys:
                    compact_props.pop(key, None)
            node = dict(node)
            node["properties"] = compact_props
            sanitized_nodes.append(node)
        records = dict(records)
        records["nodes"] = sanitized_nodes
        return records

    def extract_ego_subgraph(self, agent_id: str, hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("ego", [agent_id], max_hops=hops)

    def extract_claim_support_subgraph(self, claim_id: str, hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("claim_support", [claim_id], node_budget=50, edge_budget=100, max_hops=hops)

    def extract_event_impact_subgraph(self, event_id: str, hops: int = 3) -> dict[str, Any]:
        return self.extract_typed_subgraph("event_impact", [event_id], max_hops=hops)

    def extract_coordination_subgraph(self, coordination_id: str, hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("coordination", [coordination_id], node_budget=60, edge_budget=120, max_hops=hops)

    def extract_plan_routine_subgraph(self, agent_id: str, active_task_ids: list[str] | None = None, hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("plan_routine", [agent_id] + list(active_task_ids or []), max_hops=hops)

    def extract_belief_revision_subgraph(self, claim_ids: list[str], agent_id: str, hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("belief_revision", [agent_id, *claim_ids], node_budget=50, edge_budget=100, max_hops=hops)

    def extract_maintenance_reflection_subgraph(self, seed_ids: list[str], hops: int = 2) -> dict[str, Any]:
        return self.extract_typed_subgraph("maintenance_reflection", seed_ids, node_budget=50, edge_budget=100, max_hops=hops)

    def extract_developer_audit_subgraph(self, seed_id: str, hops: int = 3) -> dict[str, Any]:
        return self.extract_typed_subgraph("developer_audit", [seed_id], node_budget=120, edge_budget=240, max_hops=hops, enable_evidence_drilldown=True)

    def extract_diffusion_subgraph(self, seed_id: str, hops: int = 3) -> dict[str, Any]:
        return self.extract_typed_subgraph("diffusion", [seed_id], node_budget=120, edge_budget=240, max_hops=hops)

    def _primary_label(self, labels: list[str] | set[str]) -> str:
        labels_set = set(labels or [])
        for label in self.LABEL_PRIORITY:
            if label in labels_set:
                return label
        return sorted(labels_set)[0] if labels_set else "Unknown"

    def _label_counts(self, node_ids: list[str]) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for nid in node_ids:
            node = self.graph.nodes.get(nid)
            if node:
                counts[self._primary_label(node.labels)] += 1
        return dict(counts)

    def _quota_profile(self, subgraph_type: str) -> dict[str, int]:
        rc = self.retrieval_control
        if not rc:
            return {}
        profiles = getattr(rc, "per_label_quota", {}) or {}
        return dict(profiles.get(subgraph_type, {}))

    def _rc_enabled(self, key: str, default: bool = True) -> bool:
        return bool(self._rc_attr(key, default))

    def _rc_attr(self, key: str, default: Any = None) -> Any:
        rc = self.retrieval_control
        if rc is None:
            return default
        return getattr(rc, key, default)

    def _rc_dict(self, key: str) -> dict[str, Any]:
        value = self._rc_attr(key, {})
        return dict(value or {}) if isinstance(value, dict) else {}

    def _summary(self, records: dict[str, list[dict[str, Any]]], subgraph_type: str) -> str:
        label_counts: dict[str, int] = {}
        for node in records.get("nodes", []):
            primary = self._primary_label(node.get("labels", []))
            label_counts[primary] = label_counts.get(primary, 0) + 1
        summary = f"{subgraph_type} subgraph with {len(records.get('nodes', []))} nodes and {len(records.get('edges', []))} edges"
        if label_counts:
            ordered = ", ".join(f"{label}:{count}" for label, count in sorted(label_counts.items()))
            summary += f" [{ordered}]"
        return summary

    def _package(self, selection: GraphSelection, subgraph_type: str) -> dict[str, Any]:
        records = self.graph.subgraph_records(selection.node_ids, selection.edge_ids)
        return {
            "subgraph_type": subgraph_type,
            "selected_node_ids": selection.node_ids,
            "selected_edge_ids": selection.edge_ids,
            "records": records,
            "compact_summary": self._summary(records, subgraph_type),
        }
