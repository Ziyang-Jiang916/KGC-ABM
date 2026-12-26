from __future__ import annotations

import csv
from datetime import timedelta
from typing import Any

from kgc_abm.graph.scoring import RelevanceScorer
from kgc_abm.graph.subgraph import SubgraphExtractor
from kgc_abm.graph.visibility import (
    DecisionVisibilityContext,
    PROMPT_METADATA_COMPLETION_SOURCE,
    VISIBILITY_POLICY_VERSION,
    _metadata_summary_from_record,
    complete_visibility_metadata_for_prompt_projection,
    edge_visibility_reason,
    gate_prompt_visible_records,
    make_visibility_context_from_task,
    node_visibility_reason,
)
from kgc_abm.model.enums import ActionKind, DecisionType
from kgc_abm.model.records import DecisionPacket, TaskState
from kgc_abm.utils import dump_json, ensure_dir, parse_dt, short_id


class DecisionPacketBuilder:
    def __init__(self, extractor: SubgraphExtractor, scorer: RelevanceScorer) -> None:
        self.extractor = extractor
        self.scorer = scorer

    def build(self, simulation: Any, agent_id: str, route_result: dict[str, Any]) -> DecisionPacket:
        agent = simulation.agents[agent_id]
        routing = simulation.router.route(simulation, agent_id)
        decision_type = routing["decision_type"]
        active_task = simulation.next_relevant_task(agent_id)
        # Route disruption cognition is merged with router triggers so route events
        # remain simulator-derived while still entering the packet and evidence chain.
        merged_event_ids = list(dict.fromkeys([*(routing.get("event_ids", []) or []), *(route_result.get("related_event_ids", []) or [])]))
        merged_claim_ids = list(dict.fromkeys([*(routing.get("claim_ids", []) or []), *(route_result.get("related_claim_ids", []) or [])]))
        if "claim_review" not in routing and hasattr(simulation, "evaluate_claim_review_need"):
            routing = {**routing, "event_ids": merged_event_ids, "claim_ids": merged_claim_ids}
            routing["claim_review"] = simulation.evaluate_claim_review_need(agent_id, active_task, merged_claim_ids, merged_event_ids)
        else:
            routing = {**routing, "event_ids": merged_event_ids, "claim_ids": merged_claim_ids}
        availability_summary = dict(route_result.get("availability_disruption_summary", {}) or routing.get("availability_disruption_summary", {}) or {})
        claim_review = dict(routing.get("claim_review", {}) or {})
        anchor_node_ids = self._core_anchor_candidates(simulation, agent_id, active_task, route_result, routing)
        subgraphs = self._activate_subgraphs(simulation, agent_id, routing, active_task, route_result, anchor_node_ids)
        all_node_ids = sorted({node_id for sub in subgraphs for node_id in sub["selected_node_ids"]})
        all_edge_ids = sorted({edge_id for sub in subgraphs for edge_id in sub["selected_edge_ids"]})
        for node_id in anchor_node_ids:
            if node_id in simulation.graph.nodes and node_id not in all_node_ids:
                all_node_ids.append(node_id)
        for edge in simulation.graph.edges.values():
            if edge.source in anchor_node_ids or edge.target in anchor_node_ids:
                if edge.id not in all_edge_ids and self._should_include_anchor_edge(simulation, edge, anchor_node_ids, routing):
                    all_edge_ids.append(edge.id)
        current_problem = self._current_problem(decision_type, active_task, routing)
        ranked_nodes = self.scorer.rank_nodes(
            all_node_ids,
            query_text=f"{routing['trigger']} {current_problem}",
            agent_context={
                "role_tags": agent.role_tags,
                "current_place": agent.current_place,
                "active_task_name": active_task.name if active_task else "",
                "current_problem": current_problem,
            },
            anchor_node_ids=anchor_node_ids,
        )
        ranked_edges = self.scorer.rank_edges(all_edge_ids, prioritized_node_ids=[item["node_id"] for item in ranked_nodes[:8]])
        visibility_context = self._decision_visibility_context(simulation, agent_id, active_task, route_result, routing)
        visible_ranked_nodes, visible_ranked_edges, filtered_node_rows, filtered_edge_rows = self._final_prompt_visible_gate(
            simulation, ranked_nodes, ranked_edges, visibility_context
        )
        top_facts = self._compile_top_facts(visible_ranked_nodes, visible_ranked_edges)
        evidence_limit = int(getattr(simulation.config.decision_evidence, "top_k_facts_for_llm", simulation.config.scoring.top_k_facts))
        evidence_node_ids = [item["node_id"] for item in visible_ranked_nodes[:evidence_limit]]
        evidence_edge_ids = [item["edge_id"] for item in visible_ranked_edges[:evidence_limit]]
        evidence_facts = top_facts[:evidence_limit]
        hard_constraints = self._hard_constraints(simulation, agent_id, active_task, route_result)
        soft_preferences = self._soft_preferences(agent, active_task, route_result)
        candidate_actions = self._candidate_actions(simulation, agent_id, decision_type, active_task, route_result, routing)
        packet_metrics = self._deadline_metrics(simulation, agent_id, active_task, route_result)
        packet_id = short_id("packet")
        packet = DecisionPacket(
            agent_id=agent_id,
            decision_type=decision_type,
            trigger=routing["trigger"],
            current_problem=current_problem,
            current_time=simulation.world.current_time_iso(),
            agent_role_summary=f"{agent.name} / {agent.archetype} / roles={', '.join(agent.role_tags)}",
            active_subgraph_types=[sub["subgraph_type"] for sub in subgraphs],
            top_facts=evidence_facts,
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            candidate_actions=candidate_actions,
            current_place=simulation.agents[agent_id].current_place,
            task_id=str(packet_metrics.get("task_id", "")),
            task_name=str(packet_metrics.get("task_name", "")),
            task_type=str(packet_metrics.get("task_type", "")),
            earliest_start=str(packet_metrics.get("earliest_start", "")),
            latest_finish=str(packet_metrics.get("latest_finish", "")),
            estimated_arrival_time=str(packet_metrics.get("estimated_arrival_time", "")),
            estimated_travel_minutes=packet_metrics.get("estimated_travel_minutes", ""),
            deadline_margin_minutes=packet_metrics.get("deadline_margin_minutes", ""),
            safety_buffer_minutes=packet_metrics.get("safety_buffer_minutes", ""),
            latest_safe_departure_time=str(packet_metrics.get("latest_safe_departure_time", "")),
            wait_one_tick_arrival_time=str(packet_metrics.get("wait_one_tick_arrival_time", "")),
            will_be_late_if_wait=packet_metrics.get("will_be_late_if_wait", ""),
            task_window_state=str(packet_metrics.get("task_window_state", "")),
            target_facility=str(packet_metrics.get("target_facility", "")),
            facility_open_time=str(packet_metrics.get("facility_open_time", "")),
            facility_close_time=str(packet_metrics.get("facility_close_time", "")),
            agent_shift_end=str(packet_metrics.get("agent_shift_end", "")),
            student_arrival_deadline=str(packet_metrics.get("student_arrival_deadline", "")),
            pickup_start=str(packet_metrics.get("pickup_start", "")),
            pickup_deadline=str(packet_metrics.get("pickup_deadline", "")),
            risk_level=str(packet_metrics.get("risk_level", packet_metrics.get("urgency", ""))),
            related_claim_ids=list(routing.get("claim_ids", [])),
            related_event_ids=list(routing.get("event_ids", [])),
            related_coordination_ids=list(routing.get("coordination_ids", [])),
            affected_route_ids=list(route_result.get("affected_route_ids", [])),
            route_disruption_summary=dict(route_result.get("route_disruption_summary", {}) or {}),
            availability_disruption_summary=availability_summary,
            route_candidate_reason=dict(route_result.get("route_candidate_reason", {}) or {}),
            claim_review_needed=bool(claim_review.get("needed", False)),
            claim_review_reason=str(claim_review.get("reason", "") or ""),
            already_reviewed_claim_ids=list(claim_review.get("already_reviewed_claim_ids", []) or []),
            new_or_updated_claim_ids=list(claim_review.get("new_or_updated_claim_ids", []) or []),
            reviewed_claim_ids=list(claim_review.get("reviewed_claim_ids", []) or []),
            claim_review_cooldown_active=bool(claim_review.get("cooldown_active", False)),
            claim_review_state_key=str(claim_review.get("state_key", "") or ""),
            claim_review_suppressed_claim_ids=list(claim_review.get("suppressed_claim_ids", []) or []),
            route_candidates=list(route_result.get("route_candidates", []) or []),
            active_evidence=list(route_result.get("active_evidence", []) or []),
            historical_evidence=list(route_result.get("historical_evidence", []) or []),
            soft_context=list(route_result.get("soft_context", []) or []),
            source_trust_evidence=list(route_result.get("source_trust_evidence", []) or []),
            claim_confidence_evidence=list(route_result.get("claim_confidence_evidence", []) or []),
            packet_id=packet_id,
            selected_node_ids=all_node_ids,
            selected_edge_ids=all_edge_ids,
            ranked_node_ids=[item["node_id"] for item in ranked_nodes],
            ranked_edge_ids=[item["edge_id"] for item in ranked_edges],
            evidence_node_ids=evidence_node_ids,
            evidence_edge_ids=evidence_edge_ids,
            evidence_facts=evidence_facts,
            full_evidence_node_ids=[item["node_id"] for item in ranked_nodes],
            full_evidence_edge_ids=[item["edge_id"] for item in ranked_edges],
            ranked_nodes=ranked_nodes,
            ranked_edges=ranked_edges,
            prompt_visible_node_ids=[item["node_id"] for item in visible_ranked_nodes],
            prompt_visible_edge_ids=[item["edge_id"] for item in visible_ranked_edges],
            audit_full_node_ids=[item["node_id"] for item in ranked_nodes],
            audit_full_edge_ids=[item["edge_id"] for item in ranked_edges],
            filtered_from_prompt_node_ids=[row["node_id"] for row in filtered_node_rows],
            filtered_from_prompt_edge_ids=[row["edge_id"] for row in filtered_edge_rows],
            filtered_from_prompt_reasons=[*filtered_node_rows, *filtered_edge_rows],
            subgraph_summaries=[
                {
                    "subgraph_type": sub["subgraph_type"],
                    "selected_node_count": len(sub.get("selected_node_ids", [])),
                    "selected_edge_count": len(sub.get("selected_edge_ids", [])),
                    "score_summary": sub.get("score_summary", {}),
                }
                for sub in subgraphs
            ],
        )
        agent.last_active_subgraph = {
            "selected_node_ids": all_node_ids,
            "selected_edge_ids": all_edge_ids,
            "compact_summary": "; ".join(sub["compact_summary"] for sub in subgraphs),
            "subgraphs": [
                {
                    "subgraph_type": sub["subgraph_type"],
                    "compact_summary": sub["compact_summary"],
                }
                for sub in subgraphs
            ],
        }
        packet.visibility_projection_manifest = self._visibility_projection_manifest(packet, visibility_context)
        packet.llm_prompt_packet = self._build_llm_prompt_packet(packet, visible_ranked_nodes, visible_ranked_edges)
        agent.last_decision_packet = packet.to_dict()
        self._export_packet_artifacts(simulation, packet, subgraphs)
        return packet

    def _decision_visibility_context(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any], routing: dict[str, Any]) -> DecisionVisibilityContext:
        extra: dict[str, Any] = {
            "agent_id": agent_id,
            "related_coordination_ids": list(routing.get("coordination_ids", []) or []),
        }
        for key in ("backup_candidate_ids", "fallback_candidate_ids", "responsibility_ids", "visible_agent_ids", "visible_message_ids"):
            values = route_result.get(key) or routing.get(key)
            if values:
                extra[key] = values
        ctx = make_visibility_context_from_task(simulation.graph, agent_id, active_task, extra)
        # Enrich coordination context from responsibility/task nodes in the current local graph.
        try:
            if active_task is not None:
                for edge, neighbor in simulation.graph.neighbors(active_task.task_id, direction="both"):
                    if "Responsibility" in neighbor.labels:
                        ctx.responsibility_ids.add(neighbor.id)
                    if "Agent" in neighbor.labels and edge.type in {"BENEFITS", "ASSIGNED_TO", "RESPONSIBLE_FOR", "BACKUP_FOR"}:
                        ctx.visible_agent_ids.add(neighbor.id)
            for rid in list(ctx.responsibility_ids):
                for edge, neighbor in simulation.graph.neighbors(rid, direction="both"):
                    if "Agent" in neighbor.labels:
                        if edge.type == "BACKUP_FOR":
                            ctx.backup_candidate_ids.add(neighbor.id)
                        ctx.visible_agent_ids.add(neighbor.id)
        except Exception:
            pass
        return ctx

    def _final_prompt_visible_gate(
        self,
        simulation: Any,
        ranked_nodes: list[dict[str, Any]],
        ranked_edges: list[dict[str, Any]],
        visibility_context: DecisionVisibilityContext,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
        """Final prompt-visible projection after subgraph enrichment and scoring.

        This is the last gate before DecisionPacket persistence and prompt
        construction; it keeps prompt-visible IDs, llm_prompt_packet, and export
        inputs derived from the exact same visible node/edge sets.
        """

        node_lookup = {str(item.get("node_id")): simulation.graph.nodes[str(item.get("node_id"))] for item in ranked_nodes if str(item.get("node_id")) in simulation.graph.nodes}
        edge_lookup = {str(item.get("edge_id")): simulation.graph.edges[str(item.get("edge_id"))] for item in ranked_edges if str(item.get("edge_id")) in simulation.graph.edges}
        gate = gate_prompt_visible_records(
            agent_id=visibility_context.agent_id,
            candidate_nodes=ranked_nodes,
            candidate_edges=ranked_edges,
            decision_context=visibility_context,
            node_lookup=node_lookup,
            edge_lookup=edge_lookup,
        )
        complete_visibility_metadata_for_prompt_projection(
            agent_id=visibility_context.agent_id,
            visible_nodes=gate.visible_nodes,
            visible_edges=gate.visible_edges,
            decision_context=visibility_context,
            node_lookup=node_lookup,
            edge_lookup=edge_lookup,
        )
        return gate.visible_nodes, gate.visible_edges, gate.filtered_nodes, gate.filtered_edges

    def _filter_ranked_nodes_for_prompt(self, simulation: Any, ranked_nodes: list[dict[str, Any]], visibility_context: DecisionVisibilityContext) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        visible: list[dict[str, Any]] = []
        filtered: list[dict[str, str]] = []
        for item in ranked_nodes:
            node_id = str(item.get("node_id", ""))
            node_obj = simulation.graph.nodes.get(node_id)
            candidate = item if node_obj is None else node_obj
            ok, reason = node_visibility_reason(candidate, visibility_context.agent_id, visibility_context)
            if ok:
                visible.append(item)
            else:
                filtered.append({"kind": "node", "node_id": node_id, "reason": reason})
        return visible, filtered

    def _filter_ranked_edges_for_prompt(self, simulation: Any, ranked_edges: list[dict[str, Any]], visible_ranked_nodes: list[dict[str, Any]], visibility_context: DecisionVisibilityContext) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        visible_node_ids = {str(item.get("node_id")) for item in visible_ranked_nodes}
        visible: list[dict[str, Any]] = []
        filtered: list[dict[str, str]] = []
        for item in ranked_edges:
            edge_id = str(item.get("edge_id", ""))
            edge_obj = simulation.graph.edges.get(edge_id)
            if edge_obj is None:
                filtered.append({"kind": "edge", "edge_id": edge_id, "reason": "missing_edge"})
                continue
            if edge_obj.source not in visible_node_ids:
                filtered.append({"kind": "edge", "edge_id": edge_id, "source": edge_obj.source, "target": edge_obj.target, "reason": "source_not_prompt_visible"})
                continue
            if edge_obj.target not in visible_node_ids:
                filtered.append({"kind": "edge", "edge_id": edge_id, "source": edge_obj.source, "target": edge_obj.target, "reason": "target_not_prompt_visible"})
                continue
            ok, reason = edge_visibility_reason(edge_obj, simulation.graph.nodes.get(edge_obj.source), simulation.graph.nodes.get(edge_obj.target), visibility_context.agent_id, visibility_context)
            if ok:
                visible.append(item)
            else:
                filtered.append({"kind": "edge", "edge_id": edge_id, "reason": reason})
        return visible, filtered

    def _visibility_projection_manifest(self, packet: DecisionPacket, visibility_context: DecisionVisibilityContext) -> dict[str, Any]:
        return {
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "metadata_completion_source": PROMPT_METADATA_COMPLETION_SOURCE,
            "view_type": "prompt_view",
            "prompt_view_type": "llm_prompt_packet",
            "audit_view_type": "audit_packet",
            "publication_view_type": "publication_graph",
            "agent_id": packet.agent_id,
            "packet_id": packet.packet_id,
            "decision_type": packet.decision_type.value,
            "current_task_ids": sorted(visibility_context.current_task_ids),
            "beneficiary_ids": sorted(visibility_context.beneficiary_ids),
            "visible_agent_ids": sorted(visibility_context.visible_agent_ids),
            "prompt_visible_node_count": len(packet.prompt_visible_node_ids),
            "prompt_visible_edge_count": len(packet.prompt_visible_edge_ids),
            "audit_full_node_count": len(packet.audit_full_node_ids),
            "audit_full_edge_count": len(packet.audit_full_edge_ids),
            "filtered_from_prompt_node_count": len(packet.filtered_from_prompt_node_ids),
            "filtered_from_prompt_edge_count": len(packet.filtered_from_prompt_edge_ids),
            "strict_graph_semantic_contract": True,
        }

    def _build_llm_prompt_packet(self, packet: DecisionPacket, visible_ranked_nodes: list[dict[str, Any]], visible_ranked_edges: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "agent_id": packet.agent_id,
            "current_time": packet.current_time,
            "decision_type": packet.decision_type.value,
            "trigger": packet.trigger,
            "current_problem": packet.current_problem,
            "current_task": {
                "task_id": packet.task_id,
                "name": packet.task_name,
                "task_type": packet.task_type,
                "earliest_start": packet.earliest_start,
                "latest_finish": packet.latest_finish,
                "deadline_margin_minutes": packet.deadline_margin_minutes,
                "task_window_state": packet.task_window_state,
            },
            "current_place": packet.current_place,
            "target_facility": packet.target_facility,
            "route_disruption_summary": packet.route_disruption_summary,
            "availability_disruption_summary": packet.availability_disruption_summary,
            "route_candidates": packet.route_candidates,
            "visible_top_facts": packet.top_facts,
            "visible_evidence_facts": packet.evidence_facts,
            "hard_constraints": packet.hard_constraints,
            "soft_preferences": packet.soft_preferences,
            "candidate_actions": packet.candidate_actions,
            "active_evidence": packet.active_evidence,
            "historical_evidence": packet.historical_evidence[:4],
            "prompt_visible_node_ids": packet.prompt_visible_node_ids,
            "prompt_visible_edge_ids": packet.prompt_visible_edge_ids,
            "prompt_visible_node_metadata": [_metadata_summary_from_record(item, kind="node") for item in visible_ranked_nodes],
            "prompt_visible_edge_metadata": [_metadata_summary_from_record(item, kind="edge") for item in visible_ranked_edges],
            "filtered_from_prompt_counts": {
                "nodes": len(packet.filtered_from_prompt_node_ids),
                "edges": len(packet.filtered_from_prompt_edge_ids),
            },
            "filtered_from_prompt_reason_counts": {
                reason: sum(1 for row in packet.filtered_from_prompt_reasons if row.get("reason") == reason)
                for reason in sorted({str(row.get("reason")) for row in packet.filtered_from_prompt_reasons if row.get("reason")})
            },
            "visibility_projection_manifest": {
                "visibility_policy_version": VISIBILITY_POLICY_VERSION,
                "metadata_completion_source": PROMPT_METADATA_COMPLETION_SOURCE,
                "view_type": "prompt_view",
                "audit_view_type": "audit_packet",
                "agent_id": packet.agent_id,
                "packet_id": packet.packet_id,
                "prompt_visible_node_count": len(packet.prompt_visible_node_ids),
                "prompt_visible_edge_count": len(packet.prompt_visible_edge_ids),
                "filtered_from_prompt_node_count": len(packet.filtered_from_prompt_node_ids),
                "filtered_from_prompt_edge_count": len(packet.filtered_from_prompt_edge_ids),
            },
        }
        # Deliberately do not include ranked_nodes/ranked_edges/selected_node_ids/full evidence payloads.
        return payload



    def _core_anchor_candidates(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any], routing: dict[str, Any]) -> list[str]:
        anchors: list[str] = [agent_id]
        if active_task is not None:
            anchors.append(active_task.task_id)
            if active_task.beneficiary_id:
                anchors.append(active_task.beneficiary_id)
            anchors.extend(list(active_task.selected_route_ids or []))
            anchors.extend([plan.plan_id for plan in simulation.agents[agent_id].plan_history[-1:]])
        anchors.extend(list(route_result.get("route_ids", []) or []))
        anchors.extend(list(route_result.get("affected_route_ids", []) or []))
        anchors.extend(list(routing.get("event_ids", []) or []))
        anchors.extend(list(routing.get("claim_ids", []) or []))
        anchors.extend(list(routing.get("coordination_ids", []) or []))
        # Claim-linked route reliability belief nodes are important anchors for incident explanations.
        for node in simulation.graph.find_nodes(label="RouteReliabilityBelief"):
            props = node.properties
            if props.get("route_id") in set(route_result.get("affected_route_ids", []) or []) or props.get("event_id") in set(routing.get("event_ids", []) or []):
                anchors.append(node.id)
        for node in simulation.graph.find_nodes(label="AgentAvailabilityBelief"):
            props = node.properties
            if props.get("event_id") in set(routing.get("event_ids", []) or []) or props.get("claim_id") in set(routing.get("claim_ids", []) or []):
                anchors.append(node.id)
        return list(dict.fromkeys([item for item in anchors if item]))

    def _activate_subgraphs(
        self,
        simulation: Any,
        agent_id: str,
        routing: dict[str, Any],
        active_task: TaskState | None,
        route_result: dict[str, Any] | None = None,
        core_anchor_node_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        route_result = route_result or {}
        core_anchor_node_ids = core_anchor_node_ids or []
        if not simulation.config.experiment_mode.enable_typed_subgraph_activation:
            selection = simulation.graph.bfs_selection([agent_id], max_hops=1)
            sub = self.extractor._package(selection, "ego")
            sub["seed_node_ids"] = [agent_id]
            sub["candidate_node_count"] = len(selection.node_ids)
            sub["candidate_edge_count"] = len(selection.edge_ids)
            sub["selected_node_count"] = len(selection.node_ids)
            sub["selected_edge_count"] = len(selection.edge_ids)
            sub["score_summary"] = {"baseline": True}
            sub["included_reasons"] = {agent_id: "ego baseline"}
            sub["pruned_reasons"] = {}
            sub["core_anchor_node_ids"] = core_anchor_node_ids
            sub["retained_core_anchor_node_ids"] = [nid for nid in core_anchor_node_ids if nid in selection.node_ids]
            sub["pruned_core_anchor_node_ids"] = [nid for nid in core_anchor_node_ids if nid not in selection.node_ids]
            return [sub]

        subgraphs: list[dict[str, Any]] = []
        max_hops = simulation.config.scoring.max_subgraph_hops
        retrieval_context = self._retrieval_context(simulation, agent_id, active_task, route_result, routing)
        for subgraph_type in routing.get("subgraphs", []):
            seeds = self._seeds_for_subgraph(simulation, agent_id, subgraph_type, routing, active_task)
            if not seeds:
                continue
            node_budget = simulation.config.subgraph_activation.node_budget_for(subgraph_type)
            edge_budget = simulation.config.subgraph_activation.edge_budget_for(subgraph_type)
            sub = self.extractor.extract_typed_subgraph(
                subgraph_type=subgraph_type,
                seed_node_ids=seeds,
                node_budget=node_budget,
                edge_budget=edge_budget,
                max_hops=3 if subgraph_type in {"event_impact", "developer_audit"} else max_hops,
                retrieval_context=retrieval_context,
                core_anchor_node_ids=core_anchor_node_ids,
            )
            if subgraph_type == "event_impact":
                sub = self._compact_event_impact_subgraph(simulation, agent_id, active_task, route_result, routing, sub)
            subgraphs.append(sub)
        if routing["decision_type"] == DecisionType.BELIEF_REVISION and routing.get("claim_ids"):
            subgraphs.append(
                self.extractor.extract_typed_subgraph(
                    "belief_revision",
                    [agent_id, *routing.get("claim_ids", [])[:2]],
                    node_budget=simulation.config.subgraph_activation.node_budget_for("claim_support"),
                    edge_budget=simulation.config.subgraph_activation.edge_budget_for("claim_support"),
                    max_hops=max_hops,
                    retrieval_context=retrieval_context,
                    core_anchor_node_ids=core_anchor_node_ids,
                )
            )
        return subgraphs or [self.extractor.extract_typed_subgraph("ego", [agent_id], max_hops=max_hops, retrieval_context=retrieval_context, core_anchor_node_ids=core_anchor_node_ids)]

    def _retrieval_context(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any], routing: dict[str, Any]) -> dict[str, Any]:
        metrics = self._deadline_metrics(simulation, agent_id, active_task, route_result)
        selected_route_ids: list[str] = []
        if active_task is not None:
            selected_route_ids.extend(list(active_task.selected_route_ids or []))
        selected_route_ids.extend(list(route_result.get("route_ids", []) or []))
        selected_route_ids.extend(list(route_result.get("affected_route_ids", []) or []))
        candidate_route_ids: list[str] = []
        for candidate in route_result.get("route_candidates", []) or []:
            candidate_route_ids.extend(list(candidate.get("route_ids", []) or []))
        selected_route_ids.extend(candidate_route_ids)
        return {
            "agent_id": agent_id,
            "current_day": getattr(simulation.world, "current_day_index", 1),
            "current_round": getattr(simulation.world, "current_round", 0),
            "current_time": simulation.world.current_time_iso(),
            "active_task_id": active_task.task_id if active_task else "",
            "task_type": active_task.task_type if active_task else "",
            "task_name": active_task.name if active_task else "",
            "beneficiary_id": active_task.beneficiary_id if active_task else "",
            "selected_route_ids": list(dict.fromkeys(selected_route_ids)),
            "candidate_route_ids": list(dict.fromkeys(candidate_route_ids)),
            "related_event_ids": list(routing.get("event_ids", []) or []),
            "related_claim_ids": list(routing.get("claim_ids", []) or []),
            "coordination_ids": list(routing.get("coordination_ids", []) or []),
            "deadline_margin_minutes": metrics.get("deadline_margin_minutes", ""),
            "safety_buffer_minutes": metrics.get("safety_buffer_minutes", ""),
        }

    def _should_include_anchor_edge(self, simulation: Any, edge: Any, anchor_node_ids: list[str], routing: dict[str, Any]) -> bool:
        """Keep core anchors visible without reintroducing archived evidence bundles."""
        if edge.type in {"USES_IN_DECISION", "EVIDENCE_FOR_DECISION"}:
            source = simulation.graph.nodes.get(edge.source)
            target = simulation.graph.nodes.get(edge.target)
            if (source and "DecisionEpisode" in source.labels and source.properties.get("archived_for_default_traversal")) or (target and "DecisionEpisode" in target.labels and target.properties.get("archived_for_default_traversal")):
                return False
            if edge.properties.get("default_traversable") is False:
                return False
        return True

    def _seeds_for_subgraph(self, simulation: Any, agent_id: str, subgraph_type: str, routing: dict[str, Any], active_task: TaskState | None) -> list[str]:
        if subgraph_type == "ego":
            return [agent_id]
        if subgraph_type == "claim_support":
            return list(routing.get("claim_ids", []))[:2]
        if subgraph_type == "event_impact":
            return list(routing.get("event_ids", []))[:2]
        if subgraph_type == "coordination":
            return list(routing.get("coordination_ids", []))[:2] or simulation.relevant_coordination_ids(agent_id, active_task)[:2] or [agent_id]
        if subgraph_type == "plan_routine":
            return [agent_id] + ([active_task.task_id] if active_task else [])
        if subgraph_type == "belief_revision":
            return [agent_id, *routing.get("claim_ids", [])[:2]]
        if subgraph_type == "maintenance_reflection":
            return [agent_id] + ([active_task.task_id] if active_task else [])
        if subgraph_type == "developer_audit":
            return [agent_id]
        return [agent_id]

    def _compact_event_impact_subgraph(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any], routing: dict[str, Any], subgraph: dict[str, Any]) -> dict[str, Any]:
        """RC1.6 decision-local event-impact filter.

        The ordinary typed extractor is intentionally broad enough for many
        decision contexts.  For event-impact exports, paper/audit artifacts need
        the opposite: a compact graph of the current event, claim/source chain,
        affected route(s), current task, and actor/beneficiary only.  Expired
        event evidence is retained in DecisionPacket.historical_evidence, not in
        the active event-impact subgraph.
        """
        def _unique_str(values: Any) -> list[str]:
            out: list[str] = []
            for value in values or []:
                if value is None:
                    continue
                text = str(value)
                if text and text not in out:
                    out.append(text)
            return out

        route_candidates = list(route_result.get("route_candidates", []) or [])
        selected_route_ids = _unique_str(route_result.get("selected_route_ids") or route_result.get("route_ids") or [])
        affected_route_ids = _unique_str(route_result.get("affected_route_ids") or [])
        direct_route_id = str(route_result.get("direct_route_id") or "")
        if not direct_route_id:
            for candidate in route_candidates:
                candidate_routes = _unique_str(candidate.get("route_ids") or [])
                candidate_affected = set(_unique_str(candidate.get("affected_by_route_ids") or []))
                if candidate.get("affected") or candidate_affected.intersection(affected_route_ids):
                    if len(candidate_routes) == 1:
                        direct_route_id = candidate_routes[0]
                        break
        if not direct_route_id and len(affected_route_ids) == 1:
            direct_route_id = affected_route_ids[0]

        candidate_route_ids: list[str] = []
        for candidate in route_candidates:
            candidate_route_ids.extend(_unique_str(candidate.get("route_ids") or []))
        candidate_route_ids = _unique_str([*candidate_route_ids, *selected_route_ids, *affected_route_ids, *([direct_route_id] if direct_route_id else [])])
        publication_core_route_ids = _unique_str([*selected_route_ids, *affected_route_ids, *([direct_route_id] if direct_route_id else [])])
        route_set: set[str] = set(candidate_route_ids) | set(publication_core_route_ids)

        def route_selection_reason(route_id: str) -> str:
            if route_id in set(affected_route_ids) or (direct_route_id and route_id == direct_route_id):
                return "affected_direct_route"
            if route_id in set(selected_route_ids):
                return "selected_route_segment"
            if route_id in set(candidate_route_ids):
                return "candidate_route_segment"
            return "route_in_event_impact_scope"
        active_event_ids: set[str] = set(str(eid) for eid in routing.get("event_ids", []) or [] if eid)
        active_event_ids.update(str(eid) for eid in route_result.get("related_event_ids", []) or [] if eid)
        for evidence in route_result.get("active_evidence", []) or []:
            if isinstance(evidence, dict) and evidence.get("event_id"):
                active_event_ids.add(str(evidence.get("event_id")))
        historical_event_ids: set[str] = set(str(eid) for eid in route_result.get("historical_event_ids", []) or [] if eid)
        active_claim_ids: set[str] = set(str(cid) for cid in routing.get("claim_ids", []) or [] if cid)
        for evidence in route_result.get("active_evidence", []) or []:
            if isinstance(evidence, dict) and evidence.get("claim_id") and evidence.get("current_status") == "active":
                active_claim_ids.add(str(evidence.get("claim_id")))

        core_ids: set[str] = {agent_id}
        if active_task is not None:
            core_ids.add(active_task.task_id)
            if active_task.beneficiary_id:
                core_ids.add(str(active_task.beneficiary_id))
        core_ids.update(route_set)
        core_ids.update(active_event_ids)
        core_ids.update(active_claim_ids)
        for plan in simulation.graph.find_nodes(label="PlanSnapshot"):
            if plan.properties.get("agent_id") == agent_id and int(plan.properties.get("day_index", getattr(simulation.world, "current_day_index", 1)) or 1) == int(getattr(simulation.world, "current_day_index", 1)):
                core_ids.add(plan.id)

        def primary_label(node: Any) -> str:
            labels = set(getattr(node, "labels", []) or [])
            for label in ["Event", "KnowledgeClaim", "InformationItem", "RouteReliabilityBelief", "Route", "Task", "PlanSnapshot", "Agent", "RouteExperience", "TaskPattern", "Responsibility", "Obligation"]:
                if label in labels:
                    return label
            return next(iter(labels), "Unknown")

        def claim_is_current(props: dict[str, Any]) -> bool:
            if str(props.get("temporal_status") or "").lower() == "expired":
                return False
            valid_until = props.get("valid_until") or props.get("ends_at") or ""
            if valid_until:
                try:
                    if parse_dt(str(valid_until)) <= simulation.world.current_dt:
                        return False
                except Exception:
                    pass
            related_event = str(props.get("related_event") or props.get("related_event_id") or props.get("source_event_id") or "")
            related_route = str(props.get("related_route") or props.get("related_route_id") or props.get("route_id") or "")
            return bool((related_event and related_event in active_event_ids) or (related_route and related_route in route_set))

        def keep_reason(node_id: str) -> tuple[bool, str]:
            node = simulation.graph.nodes.get(node_id)
            if node is None:
                return False, "missing_node"
            label = primary_label(node)
            props = node.properties
            if node_id in core_ids:
                if label == "Event" and node_id in historical_event_ids and node_id not in active_event_ids:
                    return False, "exclude_expired_event_from_active_event_impact"
                if label == "Route":
                    return True, route_selection_reason(node_id)
                return True, "core_decision_event_impact_evidence"
            if label == "Event":
                return (node_id in active_event_ids, "active_event" if node_id in active_event_ids else "exclude_expired_or_unrelated_event")
            if label == "Route":
                return (node_id in route_set, route_selection_reason(node_id) if node_id in route_set else "exclude_unrelated_route")
            if label == "KnowledgeClaim":
                cid = str(props.get("claim_id") or node_id)
                if cid in active_claim_ids and claim_is_current(props):
                    return True, "active_claim_evidence"
                related_event = str(props.get("related_event") or props.get("related_event_id") or "")
                related_route = str(props.get("related_route") or props.get("related_route_id") or props.get("route_id") or "")
                if related_event in active_event_ids and claim_is_current(props):
                    return True, "claim_refers_to_active_event"
                # Route-only claims are intentionally not retained merely because a
                # route was considered.  Otherwise historical or broad route claims
                # can leak into the decision-local event-impact graph through
                # candidate-route expansion.  Active route-linked claims still enter
                # through active_claim_ids, which is derived from the temporal route
                # resolver and claim-evidence gate.
                return False, "exclude_historical_or_unrelated_claim"
            if label == "InformationItem":
                source_event = str(props.get("source_event_id") or props.get("related_event") or props.get("related_event_id") or "")
                if source_event in active_event_ids:
                    return True, "official_or_public_information_for_active_event"
                outgoing_claims = [edge.target for edge in simulation.graph.find_edges(source=node_id) if edge.type in {"ASSERTS", "CONTAINS_CLAIM"}]
                if any(str(cid) in active_claim_ids for cid in outgoing_claims):
                    return True, "information_asserts_active_claim"
                return False, "exclude_information_not_used_for_active_event"
            if label == "RouteReliabilityBelief":
                route_id = str(props.get("route_id") or props.get("related_route_id") or "")
                event_id = str(props.get("event_id") or props.get("related_event_id") or "")
                if route_id in route_set and event_id in active_event_ids and str(props.get("temporal_status") or "").lower() != "expired":
                    return True, "active_route_reliability_belief"
                return False, "exclude_expired_or_unrelated_route_belief"
            if label == "Task":
                return (active_task is not None and node_id == active_task.task_id, "current_task_only" if active_task is not None and node_id == active_task.task_id else "exclude_non_current_task")
            if label == "Agent":
                beneficiary = active_task.beneficiary_id if active_task is not None else ""
                return (node_id in {agent_id, beneficiary}, "actor_or_current_beneficiary" if node_id in {agent_id, beneficiary} else "exclude_other_agent_private_context")
            if label == "PlanSnapshot":
                return (props.get("agent_id") == agent_id, "current_agent_plan_snapshot" if props.get("agent_id") == agent_id else "exclude_other_agent_plan")
            if label in {"RouteExperience", "TaskPattern"}:
                route_id = str(props.get("route_id") or props.get("related_route_id") or "")
                if route_id in route_set:
                    owner = str(props.get("owner_agent_id") or props.get("agent_id") or "")
                    if not owner or owner == agent_id or props.get("visibility") in {"public", "shared", "aggregate"}:
                        return True, "route_level_experience_for_decision_route"
                return False, "exclude_unowned_or_unrelated_route_experience"
            if label in {"Responsibility", "Obligation"}:
                # Keep only the responsibility/obligation for the current task.
                # Beneficiary-only matching is intentionally too broad for
                # event_impact because the same child can have unrelated pickup
                # and dropoff responsibilities, and the same actor can own other
                # children's school responsibilities.  RC1.6.1 publication packs
                # need the decision-local responsibility, not the actor's full
                # routine context.
                task_id = str(props.get("task_id") or "")
                resp_id = str(props.get("responsibility_id") or node_id)
                active_resp_id = str(getattr(active_task, "responsibility_id", "") or "") if active_task is not None else ""
                is_current_resp = bool(active_resp_id and (resp_id == active_resp_id or node_id == active_resp_id or node_id == f"obl_{active_resp_id}"))
                is_current_task = bool(active_task is not None and task_id and task_id == active_task.task_id)
                if is_current_resp or is_current_task:
                    return True, "current_task_responsibility_context"
                return False, "exclude_unrelated_responsibility"
            return False, "exclude_broad_plan_routine_context"

        retained: list[str] = []
        excluded_rows: list[dict[str, Any]] = []
        selection_reason: dict[str, str] = {}
        for nid in list(dict.fromkeys([*(subgraph.get("selected_node_ids", []) or []), *[cid for cid in core_ids if cid in simulation.graph.nodes]])):
            keep, reason = keep_reason(str(nid))
            node = simulation.graph.nodes.get(str(nid))
            if keep:
                retained.append(str(nid))
                selection_reason[str(nid)] = reason
            elif node is not None:
                props = node.properties
                excluded_rows.append({
                    "node_id": str(nid),
                    "primary_label": primary_label(node),
                    "display_label": props.get("name") or props.get("proposition") or str(nid),
                    "reason_excluded": reason,
                    "owner_agent_id": props.get("owner_agent_id") or props.get("agent_id") or "",
                    "route_id": props.get("route_id") or props.get("related_route_id") or props.get("related_route") or "",
                    "task_id": props.get("task_id") or props.get("active_task_id") or "",
                    "source_stage": "event_impact_compaction",
                })
        retained = list(dict.fromkeys(retained))
        retained_set = set(retained)
        edge_ids = [
            eid for eid in simulation.graph.induced_edges(retained)
            if eid in simulation.graph.edges
            and simulation.graph.edges[eid].source in retained_set
            and simulation.graph.edges[eid].target in retained_set
        ]
        records = simulation.graph.subgraph_records(retained, edge_ids)
        for node_record in records.get("nodes", []):
            props = dict(node_record.get("properties", {}) or {})
            nid = str(node_record.get("id") or "")
            node_label = primary_label(simulation.graph.nodes.get(nid)) if nid in simulation.graph.nodes else "Unknown"
            props.update({
                "subgraph_scope": "event_impact",
                "decision_local_scope": True,
                "is_decision_evidence": nid in active_event_ids or nid in active_claim_ids or nid in route_set,
                "is_core_context": nid in core_ids,
                "selection_reason": route_selection_reason(nid) if node_label == "Route" else selection_reason.get(nid, "retained_event_impact_context"),
                "agent_id": agent_id,
                "task_id": active_task.task_id if active_task is not None else "",
                "active_at_decision": nid not in historical_event_ids,
                "source_stage": "event_impact_compaction",
            })
            node_record["properties"] = props
        compact = dict(subgraph)
        compact.update({
            "selected_node_ids": retained,
            "selected_edge_ids": edge_ids,
            "records": records,
            "selected_node_count": len(retained),
            "selected_edge_count": len(edge_ids),
            "retained_by_label": self._node_type_counts(simulation, retained),
            "edge_type_counts": self._edge_type_counts(simulation, edge_ids),
            "compact_summary": f"event_impact compact subgraph with {len(retained)} nodes and {len(edge_ids)} edges",
            "event_impact_manifest": {
                "agent_id": agent_id,
                "task_id": active_task.task_id if active_task is not None else "",
                "decision_time": simulation.world.current_time_iso(),
                "subgraph_scope": "event_impact",
                "view_type": "publication_view",
                "audit_view_type": "audit_packet",
                "prompt_view_note": "event_impact publication graph is not the full audit graph and is not automatically the LLM prompt graph",
                "visibility_policy_version": VISIBILITY_POLICY_VERSION,
                "event_ids": sorted(active_event_ids),
                "historical_event_ids_excluded_from_active_scope": sorted(historical_event_ids - active_event_ids),
                "selected_route_ids": selected_route_ids,
                "affected_route_ids": affected_route_ids,
                "direct_route_id": direct_route_id,
                "candidate_route_ids": candidate_route_ids,
                "publication_core_route_ids": publication_core_route_ids,
                "route_selection_reason_field": "selection_reason",
                "used_event_in_decision": bool(active_event_ids),
                "node_count": len(retained),
                "edge_count": len(edge_ids),
                "excluded_node_count": len(excluded_rows),
                "excluded_unrelated_route_count": sum(1 for row in excluded_rows if row.get("reason_excluded") == "exclude_unrelated_route"),
            },
            "excluded_nodes_audit": excluded_rows,
        })
        return compact

    def _export_packet_artifacts(self, simulation: Any, packet: DecisionPacket, subgraphs: list[dict[str, Any]]) -> None:
        if not hasattr(simulation, "subgraph_activation_trace"):
            return
        for sub in subgraphs:
            simulation.subgraph_activation_trace.append(
                {
                    "day": simulation.world.current_day_index,
                    "round": simulation.world.current_round,
                    "agent_id": packet.agent_id,
                    "decision_type": packet.decision_type.value,
                    "subgraph_type": sub.get("subgraph_type"),
                    "seed_node_ids": sub.get("seed_node_ids", []),
                    "selected_node_ids": sub.get("selected_node_ids", []),
                    "selected_edge_ids": sub.get("selected_edge_ids", []),
                    "candidate_node_count": sub.get("candidate_node_count", len(sub.get("selected_node_ids", []))),
                    "selected_node_count": sub.get("selected_node_count", len(sub.get("selected_node_ids", []))),
                    "candidate_edge_count": sub.get("candidate_edge_count", len(sub.get("selected_edge_ids", []))),
                    "selected_edge_count": sub.get("selected_edge_count", len(sub.get("selected_edge_ids", []))),
                    "score_summary": sub.get("score_summary", {}),
                    "included_reasons": sub.get("included_reasons", {}),
                    "pruned_reasons": sub.get("pruned_reasons", {}),
                    "node_budget": sub.get("node_budget", sub.get("selected_node_count", 0)),
                    "edge_budget": sub.get("edge_budget", sub.get("selected_edge_count", 0)),
                    "node_budget_hit": bool(sub.get("selected_node_count", 0) >= sub.get("node_budget", 10**9)),
                    "edge_budget_hit": bool(sub.get("selected_edge_count", 0) >= sub.get("edge_budget", 10**9)),
                    "core_anchor_node_ids": sub.get("core_anchor_node_ids", []),
                    "retained_core_anchor_node_ids": sub.get("retained_core_anchor_node_ids", []),
                    "pruned_core_anchor_node_ids": sub.get("pruned_core_anchor_node_ids", []),
                    "core_anchor_retention_rate": sub.get("core_anchor_retention_rate", 1.0),
                    "retained_by_label": sub.get("retained_by_label", {}),
                    "pruned_by_label": sub.get("pruned_by_label", {}),
                    "candidate_by_label": sub.get("candidate_by_label", {}),
                    "budget_hit_by_label": sub.get("budget_hit_by_label", {}),
                    "quota_hit_by_label": sub.get("quota_hit_by_label", {}),
                    "decision_episode_shell_ids": sub.get("decision_episode_shell_ids", []),
                    "decision_episode_drilldown_ids": sub.get("decision_episode_drilldown_ids", []),
                    "decision_episode_shell_count_used": sub.get("decision_episode_shell_count_used", 0),
                    "decision_episode_evidence_drilldown_count": sub.get("decision_episode_evidence_drilldown_count", 0),
                    "evidence_drilldown_reasons": sub.get("evidence_drilldown_reasons", {}),
                    "traversal_gating_reasons": sub.get("traversal_gating_reasons", {}),
                    "event_tier_counts": sub.get("event_tier_counts", {}),
                    "claim_tier_counts": sub.get("claim_tier_counts", {}),
                    "expired_event_filtered_count": sub.get("expired_event_filtered_count", 0),
                    "background_claim_filtered_count": sub.get("background_claim_filtered_count", 0),
                    "node_type_counts": self._node_type_counts(simulation, sub.get("selected_node_ids", [])),
                    "edge_type_counts": self._edge_type_counts(simulation, sub.get("selected_edge_ids", [])),
                    "used_node_ids": sub.get("selected_node_ids", []),
                    "used_edge_ids": sub.get("selected_edge_ids", []),
                    "used_fact_count": len(sub.get("selected_node_ids", [])) + len(sub.get("selected_edge_ids", [])),
                    "activation_reason": packet.trigger,
                    "pruning_reason_summary": "; ".join(str(v) for v in (sub.get("pruned_reasons", {}) or {}).values()),
                    "decision_id": "",
                    "packet_id": packet.packet_id,
                }
            )
        if simulation.config.export.export_decision_packets:
            packet_dir = ensure_dir(simulation.output_dir / "decision_packets")
            dump_json(packet_dir / f"{packet.packet_id}.json", packet.to_dict())
        if simulation.config.export.export_activated_subgraphs:
            sub_dir = ensure_dir(simulation.output_dir / "activated_subgraphs")
            for idx, sub in enumerate(subgraphs):
                out = sub_dir / f"{packet.packet_id}_{idx:02d}_{sub.get('subgraph_type', 'subgraph')}"
                if hasattr(simulation, "neo4j_exporter"):
                    simulation.neo4j_exporter.export_records(sub.get("records", {"nodes": [], "edges": []}), out)
                if sub.get("subgraph_type") == "event_impact":
                    manifest = dict(sub.get("event_impact_manifest") or {})
                    manifest.update({
                        "packet_id": packet.packet_id,
                        "decision_id": "",
                        "subgraph_scope": "event_impact",
                        "view_type": "publication_view",
                        "audit_view_type": "audit_packet",
                        "prompt_view_note": "publication event_impact export is separate from LLM prompt projection",
                        "visibility_policy_version": VISIBILITY_POLICY_VERSION,
                        "active_evidence_ids": [e.get("event_id") or e.get("claim_id") for e in (packet.active_evidence or []) if isinstance(e, dict)],
                        "historical_evidence_ids": [e.get("event_id") or e.get("claim_id") for e in (packet.historical_evidence or []) if isinstance(e, dict)],
                    })
                    dump_json(out / "manifest.json", manifest)
                    audit_rows = list(sub.get("excluded_nodes_audit") or [])
                    audit_path = out / "excluded_nodes_audit.csv"
                    fieldnames = ["node_id", "primary_label", "display_label", "reason_excluded", "owner_agent_id", "route_id", "task_id", "source_stage"]
                    with audit_path.open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in audit_rows:
                            writer.writerow({key: row.get(key, "") for key in fieldnames})

    def _node_type_counts(self, simulation: Any, node_ids: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node_id in node_ids:
            node = simulation.graph.nodes.get(node_id)
            if not node:
                continue
            for label in node.labels:
                counts[label] = counts.get(label, 0) + 1
        return counts

    def _edge_type_counts(self, simulation: Any, edge_ids: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for edge_id in edge_ids:
            edge = simulation.graph.edges.get(edge_id)
            if not edge:
                continue
            counts[edge.type] = counts.get(edge.type, 0) + 1
        return counts

    def _current_problem(self, decision_type: DecisionType, active_task: TaskState | None, routing: dict[str, Any]) -> str:
        if active_task is None:
            return routing["trigger"]
        return f"{decision_type.value}: {active_task.name} at {active_task.destination_place} with trigger '{routing['trigger']}'"

    def _compile_top_facts(self, ranked_nodes: list[dict[str, Any]], ranked_edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        for item in ranked_nodes[:8]:
            facts.append(
                {
                    "kind": "node",
                    "id": item["node_id"],
                    "labels": item["labels"],
                    "name": item.get("name"),
                    "score": item["score"],
                    "salient_properties": {
                        key: value
                        for key, value in item["properties"].items()
                        if key in {"name", "status", "confidence", "severity", "priority_level", "deadline", "route_reliability", "criticality", "description", "created_at", "event_type", "route_id", "related_route", "related_route_id", "related_event", "related_event_id", "related_agent", "related_agent_id", "claim_type", "unavailable_until", "unavailable_from", "proposition", "travel_time_multiplier", "source_place", "target_place", "base_travel_minutes", "task_type", "destination_place", "earliest_start", "latest_finish", "episode_shell", "decision_id", "day", "round", "decision_type", "selected_action", "active_task_id", "task_name", "selected_route_ids", "selected_route_names", "outcome", "result", "completed_on_time", "deadline_missed", "lateness_minutes", "fallback_used", "invalid_decision", "short_rationale", "summary_text", "success_count", "failure_count", "late_count", "source_decision_ids", "observed_reliability", "average_lateness", "visibility_scope", "visibility_reason", "visibility_policy_version", "metadata_source", "owner_agent_id", "private_by_owner", "allowed_agent_ids", "participants", "participant_ids", "participant_agent_ids"}
                    },
                }
            )
        for item in ranked_edges[:4]:
            edge_props = item.get("properties") if isinstance(item.get("properties"), dict) else {}
            facts.append(
                {
                    "kind": "edge",
                    "id": item["edge_id"],
                    "edge_id": item["edge_id"],
                    "type": item["type"],
                    "edge_type": item["type"],
                    "score": item["score"],
                    "source": item["source"],
                    "target": item["target"],
                    "salient_properties": {
                        key: value
                        for key, value in edge_props.items()
                        if key in {"visibility_scope", "visibility_reason", "visibility_policy_version", "metadata_source", "owner_agent_id", "private_by_owner", "allowed_agent_ids", "participants", "participant_ids", "participant_agent_ids"}
                    },
                }
            )
        return facts


    def _learned_departure_buffer(self, simulation: Any, agent_id: str, active_task: TaskState | None) -> int:
        if active_task is None:
            return 0
        best = 0
        agent = simulation.agents.get(agent_id)
        if agent is not None:
            for key, value in getattr(agent, "habit_scores", {}).items():
                if not str(key).startswith("departure_buffer:"):
                    continue
                parts = str(key).split(":")
                if len(parts) >= 3 and parts[1] in {active_task.task_type, "*"} and parts[2] in {active_task.destination_place, "*"}:
                    try:
                        best = max(best, int(float(value)))
                    except Exception:
                        pass
        for node in simulation.graph.find_nodes(label="Habit"):
            props = node.properties
            if props.get("agent_id") != agent_id:
                continue
            if props.get("habit_type") not in {"departure_buffer", "DepartureBufferHabit", None}:
                # Older Habit nodes may not carry habit_type; keep them if name matches.
                if "departure" not in str(props.get("habit_name", props.get("name", ""))).lower():
                    continue
            if props.get("task_type") and props.get("task_type") != active_task.task_type:
                continue
            if props.get("destination_place") and props.get("destination_place") != active_task.destination_place:
                continue
            try:
                best = max(best, int(props.get("recommended_departure_buffer_minutes", 0)))
            except Exception:
                continue
        return best

    def _deadline_metrics(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any]) -> dict[str, Any]:
        if active_task is None:
            return {
                "current_time": simulation.world.current_time_iso(),
                "current_place": simulation.agents[agent_id].current_place,
                "task_window_state": "none",
            }
        now = simulation.world.current_dt
        travel_minutes = int(route_result.get("travel_minutes", 0) or 0)
        if travel_minutes >= 9999:
            travel_minutes = 9999
        latest_finish = parse_dt(active_task.latest_finish)
        learned_buffer = self._learned_departure_buffer(simulation, agent_id, active_task)
        task_type = str(active_task.task_type or "").lower()
        is_pickup = "pickup" in task_type or str(getattr(active_task, "deadline_type", "")).lower() == "hard_child_pickup"
        base_buffer = 8 if is_pickup else max(5, int(getattr(simulation.config.simulation, "tick_minutes", 10) // 2))
        try:
            reliability = float(route_result.get("reliability", 1.0))
        except Exception:
            reliability = 1.0
        disruption_buffer = 5 if reliability < 0.75 else 0
        safety_buffer = base_buffer + disruption_buffer + learned_buffer
        estimated_arrival = now + timedelta(minutes=travel_minutes if travel_minutes < 9999 else 0)
        wait_arrival = now + timedelta(minutes=int(getattr(simulation.config.simulation, "tick_minutes", 10)) + (travel_minutes if travel_minutes < 9999 else 0))
        deadline_margin = int((latest_finish - estimated_arrival).total_seconds() // 60) if travel_minutes < 9999 else -9999
        latest_safe_departure = latest_finish - timedelta(minutes=(travel_minutes if travel_minutes < 9999 else 0) + safety_buffer)
        active_task.latest_safe_departure = latest_safe_departure.replace(microsecond=0).isoformat()
        will_be_late_if_wait = bool(wait_arrival > latest_finish)
        if hasattr(simulation, "_task_window_state"):
            task_window_state = simulation._task_window_state(active_task)
        elif now < parse_dt(active_task.earliest_start):
            task_window_state = "before_earliest_start"
        elif now > latest_finish:
            task_window_state = "after_latest_finish"
        elif active_task.status == "in_progress":
            task_window_state = "in_progress"
        else:
            task_window_state = "within_window"
        if now > latest_finish:
            urgency = "missed"
        elif deadline_margin <= 0:
            urgency = "critical"
        elif deadline_margin <= safety_buffer:
            urgency = "high"
        elif deadline_margin <= 2 * safety_buffer:
            urgency = "medium"
        else:
            urgency = "low"
        schedule_ctx = simulation._schedule_context_for_task(agent_id, active_task) if hasattr(simulation, "_schedule_context_for_task") else {}
        return {
            "current_time": simulation.world.current_time_iso(),
            "current_place": simulation.agents[agent_id].current_place,
            "task_id": active_task.task_id,
            "task_name": active_task.name,
            "task_type": active_task.task_type,
            "earliest_start": active_task.earliest_start,
            "latest_finish": active_task.latest_finish,
            "task_window_state": task_window_state,
            "estimated_travel_minutes": travel_minutes,
            "estimated_arrival_time": estimated_arrival.replace(microsecond=0).isoformat() if travel_minutes < 9999 else "",
            "deadline_margin_minutes": deadline_margin,
            "safety_buffer_minutes": safety_buffer,
            "learned_departure_buffer_minutes": learned_buffer,
            "latest_safe_departure_time": latest_safe_departure.replace(microsecond=0).isoformat(),
            "wait_one_tick_arrival_time": wait_arrival.replace(microsecond=0).isoformat() if travel_minutes < 9999 else "",
            "will_be_late_if_wait": will_be_late_if_wait,
            "urgency": urgency,
            "risk_level": urgency,
            **schedule_ctx,
        }

    def _hard_constraints(self, simulation: Any, agent_id: str, active_task: TaskState | None, route_result: dict[str, Any]) -> list[str]:
        constraints = [
            f"Current place: {simulation.agents[agent_id].current_place}",
            f"No global-graph access is allowed; reason only over the decision packet.",
        ]
        if active_task is not None:
            metrics = self._deadline_metrics(simulation, agent_id, active_task, route_result)
            constraints.extend(
                [
                    f"Task earliest start: {active_task.earliest_start}",
                    f"Task deadline: {active_task.latest_finish}",
                    f"Task window state: {metrics.get('task_window_state', '')}",
                    f"Task priority level: {active_task.priority_level}",
                    f"Deadline rigidity: {active_task.deadline_rigidity}",
                    f"Failure cost: {active_task.failure_cost}",
                    f"Responsibility criticality: {active_task.responsibility_criticality}",
                    f"Transferability: {active_task.transferability}",
                    f"Estimated arrival: {metrics.get('estimated_arrival_time', '')}",
                    f"Deadline margin minutes: {metrics.get('deadline_margin_minutes', '')}",
                    f"Latest safe departure: {metrics.get('latest_safe_departure_time', '')}",
                    f"Will be late if wait one tick: {metrics.get('will_be_late_if_wait', '')}",
                    f"Target facility: {metrics.get('target_facility', '')}; open={metrics.get('facility_open_time', '')}; close={metrics.get('facility_close_time', '')}",
                    f"Agent shift end: {metrics.get('agent_shift_end', '')}",
                    f"Pickup window: {metrics.get('pickup_start', '')} to {metrics.get('pickup_deadline', '')}",
                    "If a candidate has allowed=false, it is forbidden and must not be selected.",
                    "If availability_disruption_summary.active=true and current_time is before blocked_until, travel_now is a hard-constraint violation; select a structured revise_plan/defer action and preserve the original deadline failure.",
                    "If will_be_late_if_wait is true and feasible travel exists, wait is hard-blocked with block_reason=wait_would_cause_lateness; choose travel instead.",
                    "If will_be_late_if_wait is true or deadline_margin_minutes <= safety_buffer_minutes, prefer travel unless it violates a hard constraint.",
                    "If current_time > latest_finish, choose a missed-deadline recovery action when available; do not choose ordinary revise_plan.",
                    "If the agent is already at the destination, complete only when a complete_task/no_op_complete candidate is explicitly available; future pickup/return_home tasks before earliest_start must not be completed.",
                ]
            )
        if route_result.get("route_ids"):
            constraints.append(f"Best route candidate: {route_result['route_ids']} ({route_result['travel_minutes']} min, reliability={route_result['reliability']:.2f})")
            if route_result.get("route_disruption_summary"):
                summary = route_result["route_disruption_summary"]
                if str(summary.get("current_status") or "active").lower() == "active" and summary.get("active_event_ids", [summary.get("event_id")]):
                    constraints.append(
                        "Route disruption evidence: "
                        f"event={summary.get('event_id') or summary.get('event_name')}, "
                        f"affected_route={summary.get('route_id')}, reliability={summary.get('reliability')}, "
                        f"multiplier={summary.get('travel_time_multiplier')}, severity={summary.get('severity')}"
                    )
            if route_result.get("route_candidate_reason"):
                constraints.append(f"Route candidate reason: {route_result['route_candidate_reason']}")
        else:
            constraints.append("No feasible route currently available.")
        return constraints

    def _soft_preferences(self, agent: Any, active_task: TaskState | None, route_result: dict[str, Any]) -> list[str]:
        preferences = [f"Mobility preference: {agent.mobility_preference}"]
        if active_task:
            preferences.append(f"Keep plan stable when feasible for {active_task.name}")
            if active_task.destination_place == agent.work_place:
                preferences.append("Preserve work attendance while honoring family obligations.")
        if route_result.get("route_ids"):
            familiar = [rid for rid in route_result["route_ids"] if agent.route_familiarity.get(rid, 0.0) >= 0.5]
            if familiar:
                preferences.append(f"Prefer familiar routes when reliability remains acceptable: {familiar}")
        if route_result.get("affected_route_ids"):
            preferences.append(f"Avoid or downweight disrupted routes when alternatives are acceptable: {route_result.get('affected_route_ids')}")
        return preferences

    def _candidate_actions(
        self,
        simulation: Any,
        agent_id: str,
        decision_type: DecisionType,
        active_task: TaskState | None,
        route_result: dict[str, Any],
        routing: dict[str, Any],
    ) -> list[dict[str, Any]]:
        metrics = self._deadline_metrics(simulation, agent_id, active_task, route_result)
        availability_summary = dict(route_result.get("availability_disruption_summary") or {})
        if active_task is not None and hasattr(simulation, "availability_disruption_summary"):
            try:
                availability_summary = dict(simulation.availability_disruption_summary(agent_id, active_task) or availability_summary)
            except Exception:
                pass
        unavailable_active = bool(availability_summary.get("active") and availability_summary.get("blocked_until"))
        try:
            travel_minutes_value = int(route_result.get("travel_minutes", 9999) or 9999)
        except Exception:
            travel_minutes_value = 9999
        feasible_travel = bool(active_task is not None and route_result.get("route_ids") and travel_minutes_value < 9999)
        wait_blocked_by_deadline = bool(metrics.get("will_be_late_if_wait") is True and feasible_travel and not unavailable_active)
        actions: list[dict[str, Any]] = []
        agent = simulation.agents[agent_id]
        tick_minutes = int(getattr(simulation.config.simulation, "tick_minutes", 10))
        task_type = str(getattr(active_task, "task_type", "") or "").lower() if active_task else ""
        is_pickup = "pickup" in task_type

        def with_common(payload: dict[str, Any]) -> dict[str, Any]:
            merged = {**payload, **metrics}
            merged.setdefault("allowed", True)
            merged.setdefault("block_reason", "")
            return merged

        if unavailable_active and active_task is not None:
            resume_after = str(availability_summary.get("resume_after") or availability_summary.get("blocked_until") or "")
            wait_action = with_common({
                "action_id": "defer_action_due_to_constraint",
                "kind": ActionKind.WAIT.value,
                "parameters": {
                    "task_id": active_task.task_id,
                    "reason": "blocked_by_unavailability",
                    "blocked_until": str(availability_summary.get("blocked_until") or resume_after),
                    "resume_after": resume_after,
                    "blocked_intent_id": f"blocked_intent_{agent_id}_{active_task.task_id}",
                    "intended_action": "travel_now",
                    "intended_destination": active_task.destination_place,
                    "preserve_original_deadline_failure": True,
                    "computed_by_engine": True,
                },
                "summary": f"Defer movement until the active unavailability constraint ends at {resume_after}.",
                "allowed": True,
                "block_reason": "",
                "constraint_violation": False,
            })
        else:
            wait_action = with_common({
                "action_id": "wait_10min_then_travel" if active_task is not None else "wait_next_tick",
                "kind": ActionKind.WAIT.value,
                "parameters": {"minutes": tick_minutes},
                "summary": f"Wait {tick_minutes} minutes, then re-check the constrained plan.",
                "allowed": not wait_blocked_by_deadline,
                "block_reason": "wait_would_cause_lateness" if wait_blocked_by_deadline else "",
                "constraint_violation": wait_blocked_by_deadline,
            })
        if wait_blocked_by_deadline:
            wait_action["summary"] = "Deadline hard-block: waiting one tick would cause lateness while feasible travel exists."
        actions.append(wait_action)

        if active_task is not None and simulation.world.current_dt > parse_dt(active_task.latest_finish):
            actions.insert(0, with_common({
                "action_id": "missed_deadline_recovery",
                "kind": ActionKind.RECOVER_AFTER_MISSED_DEADLINE.value,
                "parameters": {
                    "task_id": active_task.task_id,
                    "failure_reason": "deadline_missed",
                    "recovery_note": "Deadline already passed; mark task as missed and update reflection/maintenance evidence.",
                },
                "summary": f"Recover after missed deadline for {active_task.name}.",
                "allowed": True,
            }))
            return actions

        if active_task is not None and agent.current_place == active_task.destination_place:
            allowed = False
            reason = "not_at_destination"
            if hasattr(simulation, "can_auto_complete_at_destination"):
                allowed, reason = simulation.can_auto_complete_at_destination(agent, active_task, "candidate_action")
            elif simulation.world.current_dt >= parse_dt(active_task.earliest_start):
                allowed, reason = True, "already_at_destination_after_earliest_start"
            if allowed:
                actions.insert(0, with_common({
                    "action_id": "complete_task_now",
                    "kind": ActionKind.COMPLETE_TASK.value,
                    "parameters": {"task_id": active_task.task_id, "completion_reason": reason},
                    "summary": f"Complete {active_task.name} because the agent is already at {active_task.destination_place} and the task window permits no-op completion.",
                    "auto_completion_allowed": True,
                    "auto_completion_block_reason": "",
                }))
                return actions
            metrics = {**metrics, "auto_completion_allowed": False, "auto_completion_block_reason": reason}

        travel_blocked = False
        travel_block_reason = ""
        if unavailable_active:
            travel_blocked = True
            travel_block_reason = "agent_unavailable_until"
        if active_task is not None and hasattr(simulation, "_ordinary_early_leave_violation"):
            blocked, block_reason, _shift = simulation._ordinary_early_leave_violation(agent_id, active_task)
            if blocked and not travel_blocked:
                travel_blocked = True
                travel_block_reason = str(block_reason or "")
        if active_task is not None and route_result.get("route_ids"):
            actions.append(with_common({
                "action_id": "travel_now",
                "kind": ActionKind.TRAVEL.value,
                "parameters": {
                    "task_id": active_task.task_id,
                    "destination_place": active_task.destination_place,
                    "route_ids": route_result["route_ids"],
                },
                "summary": f"Travel toward {active_task.destination_place} via {route_result['route_ids']}.",
                "allowed": not travel_blocked,
                "block_reason": travel_block_reason,
                "constraint_violation": travel_blocked,
            }))

        latest_safe = str(metrics.get("latest_safe_departure_time", "") or "")
        if active_task is not None and is_pickup and latest_safe:
            try:
                latest_safe_dt = parse_dt(latest_safe)
                if latest_safe_dt > simulation.world.current_dt:
                    actions.append(with_common({
                        "action_id": "wait_until_latest_safe_departure",
                        "kind": ActionKind.WAIT.value,
                        "parameters": {"until": latest_safe, "task_id": active_task.task_id},
                        "summary": f"Wait within the legal pickup window until the latest safe departure {latest_safe}.",
                        "allowed": not wait_blocked_by_deadline and not travel_blocked,
                        "block_reason": "wait_would_cause_lateness" if wait_blocked_by_deadline else (travel_block_reason if travel_blocked else ""),
                        "constraint_violation": wait_blocked_by_deadline or travel_blocked,
                    }))
            except Exception:
                pass

        backup_pressure = bool(active_task is not None and (decision_type == DecisionType.COORDINATION_REQUEST or (is_pickup and (travel_blocked or str(metrics.get("risk_level", "")).lower() in {"critical", "high", "missed"}))))
        if backup_pressure and active_task is not None:
            for backup in simulation.available_backups_for_task(active_task)[:3]:
                actions.append(with_common({
                    "action_id": f"request_backup_{backup['agent_id']}",
                    "kind": ActionKind.REQUEST_BACKUP.value,
                    "parameters": {"task_id": active_task.task_id, "backup_agent_id": backup["agent_id"], "reason": routing["trigger"]},
                    "summary": f"Request backup from {backup['agent_id']} for {active_task.name}.",
                    "allowed": bool(backup.get("delegation_feasibility", 0.0) > 0),
                    "block_reason": "backup_not_feasible" if float(backup.get("delegation_feasibility", 0.0)) <= 0 else "",
                    "backup_candidate": backup,
                }))

        if decision_type in {DecisionType.PLAN_REVISION, DecisionType.DAILY_PLANNING, DecisionType.BELIEF_REVISION} and active_task is not None:
            if unavailable_active:
                resume_after = str(availability_summary.get("resume_after") or availability_summary.get("blocked_until") or "")
                actions.append(with_common({
                    "action_id": "revise_plan_due_to_constraint",
                    "kind": ActionKind.REVISE_PLAN.value,
                    "parameters": {
                        "task_id": active_task.task_id,
                        "route_ids": route_result.get("route_ids", []),
                        "plan_note": f"Revise plan for {active_task.name}: travel is blocked until {resume_after} by active unavailability.",
                        "reason": "blocked_by_unavailability",
                        "blocked_by_event_id": str(availability_summary.get("event_id") or ""),
                        "blocked_until": str(availability_summary.get("blocked_until") or resume_after),
                        "resume_after": resume_after,
                        "blocked_intent_id": f"blocked_intent_{agent_id}_{active_task.task_id}",
                        "intended_action": "travel_now",
                        "intended_destination": active_task.destination_place,
                        "preserve_original_deadline_failure": True,
                        "computed_by_engine": True,
                    },
                    "summary": f"Revise the plan because active unavailability blocks travel until {resume_after}; preserve any original deadline failure for audit.",
                    "allowed": True,
                }))
            actions.append(with_common({
                "action_id": "revise_plan",
                "kind": ActionKind.REVISE_PLAN.value,
                "parameters": {"task_id": active_task.task_id, "route_ids": route_result.get("route_ids", []), "plan_note": f"Revise plan for {active_task.name}"},
                "summary": f"Revise the plan for {active_task.name} using the current graph evidence.",
                "allowed": True,
            }))

        if decision_type == DecisionType.COORDINATION_RESPONSE:
            for episode_id in routing.get("coordination_ids", [])[:1]:
                actions.extend([
                    {"action_id": "accept_coordination", "kind": ActionKind.RESPOND_COORDINATION.value, "parameters": {"episode_id": episode_id, "response": "accepted"}, "summary": f"Accept coordination request {episode_id} if feasible.", "allowed": True},
                    {"action_id": "reject_coordination", "kind": ActionKind.RESPOND_COORDINATION.value, "parameters": {"episode_id": episode_id, "response": "rejected"}, "summary": f"Reject coordination request {episode_id} if infeasible.", "allowed": True},
                ])

        claim_review = dict(routing.get("claim_review", {}) or {})
        claim_ids_for_update = list(claim_review.get("new_or_updated_claim_ids", []) or [])
        if not claim_ids_for_update and decision_type == DecisionType.BELIEF_REVISION:
            claim_ids_for_update = list(routing.get("claim_ids", []) or [])
        if routing.get("claim_ids") and claim_review.get("needed", decision_type == DecisionType.BELIEF_REVISION) and claim_ids_for_update:
            actions.append(with_common({
                "action_id": "update_belief",
                "kind": ActionKind.UPDATE_BELIEF.value,
                "parameters": {"claim_ids": list(dict.fromkeys(claim_ids_for_update)), "task_id": active_task.task_id if active_task else "", "claim_review_reason": claim_review.get("reason", "")},
                "summary": "Update belief state for new, changed, or newly relevant claims.",
                "allowed": True,
            }))
        return actions
