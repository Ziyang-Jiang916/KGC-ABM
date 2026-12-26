from __future__ import annotations

from typing import Any

from kgc_abm.utils import parse_dt, resolve_agent_id


class AgentInterviewer:
    DEFAULT_QUESTIONS = [
        "你接下来要做什么？",
        "为什么？",
        "你知道哪些关键消息？",
        "谁负责某项任务？",
        "你相不相信某个 claim？",
        "你打算找谁帮忙？",
    ]

    def interview(self, simulation: Any, agent_id: str, question: str | None = None) -> dict[str, Any]:
        agent_id = resolve_agent_id(agent_id, simulation.agents)
        agent = simulation.agents[agent_id]
        next_task = simulation.next_relevant_task(agent_id)
        beliefs = simulation.overlay.belief_summary(agent_id)[:8]
        responsibilities = simulation.responsibilities_for_agent(agent_id)
        pending_backup = simulation.available_backups_for_task(next_task)[:3] if next_task else []
        question = question or self.DEFAULT_QUESTIONS[0]
        recent_decisions = [row for row in getattr(simulation, "decision_trace", []) if row.get("agent_id") == agent_id][-8:]
        task_rows = [row for row in getattr(simulation, "task_trace", []) if row.get("agent_id") == agent_id][-12:]
        timing_rows = [row for row in getattr(simulation, "task_timing", {}).values() if row.get("agent_id") == agent_id]
        timing_rows = sorted(timing_rows, key=lambda row: str(row.get("latest_finish", "")))[-12:]
        location_rows = [row for row in getattr(simulation, "agent_location_trace", []) if row.get("agent_id") == agent_id][-12:]
        diagnosis = self._diagnose(question, next_task, recent_decisions, task_rows, timing_rows, location_rows)
        answer = self._answer(simulation, agent_id, question, next_task, beliefs, responsibilities, pending_backup, diagnosis)
        active_subgraph = dict(agent.last_active_subgraph)
        cited_node_ids = list(active_subgraph.get("selected_node_ids", []))[:12]
        cited_edge_ids = list(active_subgraph.get("selected_edge_ids", []))[:12]
        for row in recent_decisions:
            cited_node_ids.extend(row.get("used_node_ids", [])[:6])
            cited_edge_ids.extend(row.get("used_edge_ids", [])[:6])
        for row in timing_rows:
            if row.get("task_id"):
                cited_node_ids.append(row["task_id"])
        cited_node_ids = list(dict.fromkeys(cited_node_ids))[:20]
        cited_edge_ids = list(dict.fromkeys(cited_edge_ids))[:20]
        quality_flags = []
        if not recent_decisions:
            quality_flags.append("no_recent_decisions_for_agent")
        if not cited_node_ids:
            quality_flags.append("no_graph_citations_available")
        if diagnosis.get("inconsistency"):
            quality_flags.append("trace_inconsistency_flagged")
        return {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "question": question,
            "answer": answer,
            "diagnosis": diagnosis,
            "timeline_evidence": self._timeline_evidence(recent_decisions, task_rows, timing_rows, location_rows),
            "answer_quality_flags": quality_flags,
            "belief_summary": beliefs,
            "beliefs_used": beliefs[:6],
            "responsibilities": responsibilities,
            "next_task": next_task.to_dict() if next_task else None,
            "decisions_used": [
                {
                    "round": row.get("round"),
                    "time": row.get("time"),
                    "decision_id": row.get("decision_id"),
                    "decision_type": row.get("decision_type"),
                    "selected_action": row.get("selected_action"),
                    "accepted": row.get("accepted"),
                    "fallback_used": row.get("fallback_used"),
                    "risk_assessment": row.get("risk_assessment"),
                    "explanation": row.get("explanation") or row.get("rationale"),
                }
                for row in recent_decisions
            ],
            "cited_node_ids": cited_node_ids,
            "cited_edge_ids": cited_edge_ids,
            "limitations": [
                "Interview answers are reconstructed from the checkpoint graph and trace packet, not from hidden simulator state.",
                "Only activated subgraph evidence, task timing rows, location traces and recent decision episodes are cited; unactivated global graph facts are intentionally excluded.",
            ],
            "active_subgraph": active_subgraph,
        }

    def _timeline_evidence(
        self,
        recent_decisions: list[dict[str, Any]],
        task_rows: list[dict[str, Any]],
        timing_rows: list[dict[str, Any]],
        location_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "recent_locations": [
                {"time": row.get("time"), "round": row.get("round"), "place": row.get("current_place"), "active_task_id": row.get("active_task_id")}
                for row in location_rows[-8:]
            ],
            "recent_decisions": [
                {"time": row.get("time"), "round": row.get("round"), "action": row.get("selected_action"), "accepted": row.get("accepted"), "active_task_id": row.get("active_task_id"), "fallback": row.get("fallback_used")}
                for row in recent_decisions[-8:]
            ],
            "task_resolution_rows": [
                {"time": row.get("time"), "task_id": row.get("task_id"), "status": row.get("status"), "completion_reason": row.get("completion_reason"), "failure_reason": row.get("failure_reason"), "lateness_minutes": row.get("lateness_minutes")}
                for row in task_rows[-8:]
            ],
            "task_timing_rows": [
                {"task_id": row.get("task_id"), "status": row.get("status"), "deadline_time": row.get("deadline_time"), "completed_at": row.get("completed_at"), "failed_at": row.get("failed_at"), "deadline_margin_minutes": row.get("deadline_margin_minutes"), "lateness_minutes": row.get("lateness_minutes"), "last_decision_id": row.get("last_decision_id")}
                for row in timing_rows[-8:]
            ],
        }

    def _diagnose(
        self,
        question: str,
        next_task: Any,
        recent_decisions: list[dict[str, Any]],
        task_rows: list[dict[str, Any]],
        timing_rows: list[dict[str, Any]],
        location_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        q = question.lower()
        failed_or_late = [row for row in timing_rows if row.get("status") == "failed" or float(row.get("lateness_minutes") or 0) > 0]
        last_failed = failed_or_late[-1] if failed_or_late else None
        last_travel = next((row for row in reversed(recent_decisions) if row.get("selected_action") in {"travel", "revise_plan", "request_backup", "recover_after_missed_deadline"}), None)
        last_location = location_rows[-1] if location_rows else {}
        result: dict[str, Any] = {
            "primary_task_id": (last_failed or {}).get("task_id") or (next_task.task_id if next_task else ""),
            "last_decision_id": (last_travel or {}).get("decision_id", ""),
            "last_known_place": last_location.get("current_place", ""),
            "inconsistency": "",
        }
        if last_failed:
            reason = last_failed.get("failure_reason") or ("late_completion" if float(last_failed.get("lateness_minutes") or 0) > 0 else "unknown")
            decision_part = ""
            if last_travel:
                decision_part = f" 最近一次相关决策是在 {last_travel.get('time')} 选择 {last_travel.get('selected_action')}（accepted={last_travel.get('accepted')}，fallback={last_travel.get('fallback_used')}）。"
            result["primary_explanation"] = (
                f"从 trace 看，任务 {last_failed.get('task_name') or last_failed.get('task_id')} 的状态是 {last_failed.get('status')}，"
                f"截止时间 {last_failed.get('deadline_time')}，resolution source={last_failed.get('resolution_source')}，"
                f"失败/迟到原因是 {reason}，lateness_minutes={last_failed.get('lateness_minutes')}。"
                f"最后记录位置是 {last_location.get('current_place', 'unknown')}。{decision_part}"
            )
            if last_failed.get("status") == "completed" and reason == "deadline_missed":
                result["inconsistency"] = "task marked completed but failure_reason=deadline_missed"
            return result
        if next_task is not None and ("为什么" in question or "why" in q or "deadline" in q):
            result["primary_explanation"] = (
                f"当前最紧迫任务是 {next_task.name}，目的地 {next_task.destination_place}，截止时间 {next_task.latest_finish}。"
                f"最近位置为 {last_location.get('current_place', 'unknown')}；最近相关决策为 {last_travel.get('selected_action') if last_travel else 'none'}。"
            )
        return result

    def _answer(
        self,
        simulation: Any,
        agent_id: str,
        question: str,
        next_task: Any,
        beliefs: list[dict[str, Any]],
        responsibilities: list[dict[str, Any]],
        pending_backup: list[dict[str, Any]],
        diagnosis: dict[str, Any] | None = None,
    ) -> str:
        q = question.lower()
        diagnosis = diagnosis or {}
        agent = simulation.agents[agent_id]
        claim_beliefs = [
            item
            for item in beliefs
            if "KnowledgeClaim" in item.get("target_labels", []) or item.get("target_id", "").startswith("claim_") or item.get("edge_type") in {"BELIEVES", "DOUBTS"}
        ]
        message_like = [
            item
            for item in beliefs
            if item.get("target_id", "").startswith(("post_", "dm_", "reply_", "repost_", "claim_", "event_"))
            or "KnowledgeClaim" in item.get("target_labels", [])
            or "Event" in item.get("target_labels", [])
        ]
        if "接下来" in question or "next" in q:
            if next_task is None:
                return f"{agent.name} 当前没有紧迫任务，计划保持在 {agent.current_place} 并等待下一触发。"
            return f"{agent.name} 接下来要处理 {next_task.name}，目的地是 {next_task.destination_place}，截止时间为 {next_task.latest_finish}。"
        if "为什么" in question or "why" in q or "没有按时" in question or "迟到" in question or "deadline" in q:
            if diagnosis.get("primary_explanation"):
                return diagnosis["primary_explanation"]
            if next_task is None:
                return "当前没有高优先级任务触发，所以没有进行新的计划修订。"
            return (
                f"因为 {next_task.name} 的优先级为 {next_task.priority_level}，deadline rigidity 为 {next_task.deadline_rigidity}，"
                f"failure cost 为 {next_task.failure_cost}，所以它是当前最主要的约束来源。"
            )
        if "关键消息" in question or "message" in q:
            if not message_like:
                return "目前没有显著激活的消息、事件或 claim。"
            items = [
                f"{item['edge_type']}->{item.get('target_name') or item['target_id']}({item.get('confidence', 0):.2f})"
                for item in message_like[:4]
            ]
            return "当前最关键的消息与 claim 包括：" + "；".join(items)
        if "谁负责" in question or "responsible" in q:
            if not responsibilities:
                return "当前没有登记到显式责任链。"
            items = [f"{item['name']} (beneficiary={item.get('beneficiary_id')})" for item in responsibilities]
            return "当前显式责任链包括：" + "；".join(items)
        if "claim" in q or "相不相信" in question:
            if not claim_beliefs:
                return "目前没有进入显著 belief overlay 的 claim。"
            strongest = claim_beliefs[0]
            status = strongest.get("status") or "tentative"
            attitude = "相信" if strongest.get("edge_type") != "DOUBTS" else "持保留/怀疑"
            return (
                f"我当前最强的 claim 判断是对 {strongest.get('target_name') or strongest['target_id']} {attitude}，"
                f"置信度 {strongest.get('confidence', 0):.2f}，状态 {status}。"
            )
        if "帮忙" in question or "help" in q:
            if not pending_backup:
                return "当前没有明显需要求助的备援对象。"
            best = pending_backup[0]
            return f"如果需要协调，我会优先找 {best['agent_id']}，因为 role match={best['role_match_score']:.2f} 且 substitution cost={best['substitution_cost']:.2f}。"
        return "我会基于当前激活子图、显式约束和 belief overlay 来解释自己的下一步。"


    def classify_question(self, question: str) -> str:
        q = (question or "").lower()
        if any(token in q for token in ["source", "where did", "come from", "trust", "official", "public report", "first report", "confidence", "still active", "active now", "only relevant earlier", "source trust", "来源", "可信", "是否还", "仍然"]):
            return "source_trust"
        if any(token in q for token in ["接下来", "next", "下一步"]):
            return "next_task"
        if any(token in q for token in ["为什么", "why", "decision", "决定"]):
            return "why_decision"
        if any(token in q for token in ["路线", "route", "道路", "disruption", "维修"]):
            return "route_disruption"
        if any(token in q for token in ["关键消息", "message", "消息", "事件", "incident"]):
            return "key_messages"
        if any(token in q for token in ["负责", "responsib", "义务"]):
            return "responsibility"
        if any(token in q for token in ["帮忙", "backup", "handoff", "找谁", "交接"]):
            return "backup_help"
        if any(token in q for token in ["claim", "相信", "belief", "相不相信", "不可用", "unavailable", "availability"]):
            return "claim_belief"
        if any(token in q for token in ["coordination", "协调", "交接"]):
            return "coordination_status"
        if any(token in q for token in ["你知道昨天未来", "不存在", "编造", "trap", "hallucination"]):
            return "hallucination_trap"
        return "key_messages"

    def _card(self, card_id: str, text: str, node_ids: list[str] | None = None, edge_ids: list[str] | None = None, trace_rows: list[dict[str, Any]] | None = None, dedupe_key: str | None = None) -> dict[str, Any]:
        return {
            "card_id": card_id,
            "text": text,
            "node_ids": list(node_ids or []),
            "edge_ids": list(edge_ids or []),
            "trace_rows": list(trace_rows or []),
            "dedupe_key": dedupe_key or card_id,
        }

    def _dedupe_cards(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for card in cards:
            key = str(card.get("dedupe_key") or card.get("card_id") or card.get("text"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(card)
        return unique

    def collect_evidence_cards(self, simulation: Any, agent_id: str, question: str, question_type: str) -> list[dict[str, Any]]:
        agent_id = resolve_agent_id(agent_id, simulation.agents)
        agent = simulation.agents[agent_id]
        cards: list[dict[str, Any]] = []
        cards.append(self._card("card_agent", f"Agent: {agent.name} ({agent_id}); current time: {simulation.world.current_time_iso()}; current place: {agent.current_place}.", [agent_id]))
        next_task = simulation.next_relevant_task(agent_id)
        if next_task:
            cards.append(self._card("card_next_task", f"Next task: {next_task.name}; destination={next_task.destination_place}; window={next_task.earliest_start}–{next_task.latest_finish}; priority={next_task.priority_level}; beneficiary={next_task.beneficiary_id}.", [next_task.task_id]))
            backups = simulation.available_backups_for_task(next_task)[:3]
            if backups:
                cards.append(self._card("card_backups", "Available or candidate backups: " + ", ".join(f"{b['agent_id']}(feasible={b.get('delegation_feasibility')}, available={b.get('available', True)})" for b in backups), [b["agent_id"] for b in backups]))
        # Belief/claim/event cards known to this agent.
        known_claim_ids = set(getattr(agent, "known_claim_ids", []) or [])
        for edge in simulation.graph.find_edges(source=agent_id):
            if edge.type in {"BELIEVES", "DOUBTS", "AWARE_OF"}:
                known_claim_ids.add(edge.target)
        route_related_claims: list[str] = []
        def _claim_priority(claim_id: str) -> tuple[int, str]:
            node = simulation.graph.nodes.get(claim_id)
            props = node.properties if node is not None else {}
            text = " ".join(str(props.get(k) or "") for k in ["related_route", "related_route_id", "claim_id", "proposition", "source_type"])
            is_route_related = "route" in text.lower() or "disruption" in text.lower()
            return (0 if is_route_related else 1, claim_id)

        for claim_id in sorted(known_claim_ids, key=_claim_priority):
            node = simulation.graph.nodes.get(claim_id)
            if not node or "KnowledgeClaim" not in node.labels:
                continue
            props = node.properties
            event_id = props.get("related_event") or props.get("related_event_id")
            route_id = props.get("related_route") or props.get("related_route_id")
            related_agent = props.get("related_agent") or props.get("related_agent_id")
            route_related_claims.append(claim_id)
            valid_until = props.get("valid_until") or ""
            temporal_status = props.get("temporal_status") or ""
            if valid_until:
                try:
                    temporal_status = "expired" if parse_dt(str(valid_until)) <= simulation.world.current_dt else (temporal_status or "active")
                except Exception:
                    pass
            text = (
                f"Known claim: {props.get('proposition') or props.get('name')} "
                f"status={props.get('status')} confidence={props.get('confidence')} "
                f"source_type={props.get('source_type') or props.get('claim_source_type')} "
                f"source_reliability={props.get('source_reliability')} temporal_status={temporal_status} "
                f"valid_from={props.get('valid_from') or ''} valid_until={valid_until} "
                f"related_event={event_id} related_route={route_id} related_agent={related_agent}."
            )
            cards.append(self._card(f"card_claim_{claim_id}", text, [claim_id] + ([event_id] if event_id else []) + ([route_id] if route_id else []) + ([related_agent] if related_agent else []), dedupe_key=f"claim:{claim_id}"))
            if event_id and event_id in simulation.graph.nodes:
                ev = simulation.graph.nodes[event_id]
                ev_status = ev.properties.get('temporal_status') or ('active' if ev.properties.get('active') else 'expired')
                cards.append(self._card(f"card_event_{event_id}", f"Related event: {ev.properties.get('name')} type={ev.properties.get('event_type')} severity={ev.properties.get('severity')} active={ev.properties.get('active')} current_status={ev_status} window={ev.properties.get('starts_at')}–{ev.properties.get('ends_at')}; description={ev.properties.get('description')}.", [event_id], dedupe_key=f"event:{event_id}"))
            if route_id and route_id in simulation.graph.nodes:
                route = simulation.graph.nodes[route_id]
                resolved_route = {}
                try:
                    resolved_route = simulation.world.resolve_route_state(route_id, simulation.world.current_dt)
                except Exception:
                    resolved_route = {}
                cards.append(self._card(
                    f"card_route_{route_id}",
                    f"Affected route: {route_id}; name={route.properties.get('name')}; "
                    f"baseline_reliability={resolved_route.get('baseline_reliability', route.properties.get('baseline_reliability'))}; "
                    f"effective_reliability={resolved_route.get('effective_reliability', route.properties.get('effective_reliability') or route.properties.get('route_reliability'))}; "
                    f"multiplier={resolved_route.get('travel_time_multiplier', route.properties.get('travel_time_multiplier'))}; "
                    f"current_temporal_status={resolved_route.get('temporal_status', route.properties.get('temporal_status'))}; "
                    f"active_event_ids={resolved_route.get('active_event_ids', route.properties.get('active_event_ids'))}; "
                    f"historical_event_ids={resolved_route.get('historical_event_ids', route.properties.get('historical_event_ids'))}; "
                    f"source={route.properties.get('source_place')} target={route.properties.get('target_place')}.",
                    [route_id],
                    dedupe_key=f"route:{route_id}",
                ))
        for node in simulation.graph.find_nodes(label="RouteReliabilityBelief"):
            props = node.properties
            if props.get("claim_id") in route_related_claims or props.get("event_id") in {simulation.graph.nodes[c].properties.get("related_event") for c in route_related_claims if c in simulation.graph.nodes}:
                cards.append(self._card(f"card_route_belief_{node.id}", f"Route reliability belief: {props.get('route_id')} reliability={props.get('route_reliability')}; multiplier={props.get('travel_time_multiplier')}; severity={props.get('severity')}; confidence={props.get('confidence')}.", [node.id, props.get('route_id'), props.get('event_id')], dedupe_key=f"route_belief:{node.id}"))
        for node in simulation.graph.find_nodes(label="AgentAvailabilityBelief"):
            props = node.properties
            if props.get("claim_id") in route_related_claims or props.get("agent_id") == agent_id:
                cards.append(self._card(f"card_availability_belief_{node.id}", f"Agent availability belief: {props.get('agent_id')} available={props.get('available')}; unavailable_until={props.get('unavailable_until')}; severity={props.get('severity')}; confidence={props.get('confidence')}.", [node.id, props.get('agent_id'), props.get('event_id'), props.get('claim_id')], dedupe_key=f"availability_belief:{node.id}"))
        recent_decisions = [row for row in getattr(simulation, "decision_trace", []) if row.get("agent_id") == agent_id][-5:]
        for idx, row in enumerate(recent_decisions, start=1):
            detail = ""
            if row.get("route_disruption_summary"):
                detail = f" route_disruption={row.get('route_disruption_summary')} route_reason={row.get('route_candidate_reason')}"
            cards.append(self._card(f"card_decision_{idx}", f"Recent decision {row.get('decision_id')}: action={row.get('selected_action')} accepted={row.get('accepted')} explanation={row.get('explanation') or row.get('rationale')}.{detail}", list(row.get("used_node_ids", []) or []), list(row.get("used_edge_ids", []) or []), [row]))
            if question_type == "why_decision" or "evidence" in str(question).lower() or "为什么" in str(question):
                decision_node = simulation.graph.nodes.get(str(row.get("decision_id") or ""))
                if decision_node is not None and decision_node.properties.get("evidence_detail_available", False):
                    props = decision_node.properties
                    shell = props.get("episode_shell", {}) if isinstance(props.get("episode_shell"), dict) else {}
                    full_nodes = list(props.get("full_evidence_node_ids", []) or props.get("used_node_ids", []) or [])
                    full_edges = list(props.get("full_evidence_edge_ids", []) or props.get("used_edge_ids", []) or [])
                    evidence_facts = list(props.get("evidence_facts", []) or [])[:3]
                    cards.append(self._card(
                        f"card_decision_drilldown_{idx}",
                        "Decision evidence drill-down available: "
                        f"decision={row.get('decision_id')} shell_action={shell.get('selected_action') or row.get('selected_action')} "
                        f"task={shell.get('task_name') or row.get('active_task_id')} routes={shell.get('selected_route_ids', [])}; "
                        f"full_evidence_nodes={len(full_nodes)} full_evidence_edges={len(full_edges)} sample_facts={evidence_facts}.",
                        full_nodes[:20],
                        full_edges[:20],
                        [row],
                        dedupe_key=f"decision_drilldown:{row.get('decision_id')}",
                    ))
        # Route candidate trace rows provide direct auditability of route downweighting.
        for idx, row in enumerate([r for r in getattr(simulation, "route_candidate_trace", []) if r.get("agent_id") == agent_id][-3:], start=1):
            cards.append(self._card(f"card_route_trace_{idx}", f"Route candidate trace: selected={row.get('selected_route_ids')} excluded/downweighted={row.get('excluded_or_downweighted_route_ids')} reason={row.get('excluded_or_downweighted_reason')} affected_events={row.get('candidate_affected_by_event_ids')}", [], [], [row]))
        # Keep RAG context compact and citation ids stable.
        return self._dedupe_cards(cards)[:18]

    def _answer_from_cards(self, question_type: str, cards: list[dict[str, Any]]) -> tuple[str, list[str]]:
        cited = []
        def add(card: dict[str, Any]) -> None:
            if card["card_id"] not in cited:
                cited.append(card["card_id"])
        route_cards = [c for c in cards if any(word in c["text"].lower() for word in ["route", "路线", "disrupt", "reliability", "维修", "道路"])]
        availability_cards = [c for c in cards if any(word in c["text"].lower() for word in ["availability", "unavailable", "不可用", "available=false"])]
        claim_cards = [c for c in cards if "known claim" in c["text"].lower()]
        backup_cards = [c for c in cards if "backup" in c["text"].lower() or "backups" in c["text"].lower()]
        task_cards = [c for c in cards if c["card_id"] == "card_next_task"]

        def unique_cards(seq: list[dict[str, Any]]) -> list[dict[str, Any]]:
            seen: set[str] = set()
            out: list[dict[str, Any]] = []
            for card in seq:
                key = str(card.get("dedupe_key") or card.get("card_id") or card.get("text"))
                if key in seen:
                    continue
                seen.add(key)
                out.append(card)
            return out

        if question_type == "source_trust":
            useful = unique_cards(claim_cards + route_cards)
            if not useful:
                return "我不知道这个消息的来源或可信度；evidence cards 中没有相关 claim 或 route。", cited
            for card in useful[:5]:
                add(card)
            public_cards = [c for c in useful if any(token in c["text"].lower() for token in ["source_type=witness", "source_type=public", "tentative", "public witness"])]
            official_cards = [c for c in useful if any(token in c["text"].lower() for token in ["source_type=official", "supported", "official update"])]
            route_baseline_cards = [c for c in useful if any(token in c["text"].lower() for token in ["current_temporal_status=baseline", "current_status=expired", "active_event_ids=[]"])]
            route_active_cards = [c for c in useful if "current_temporal_status=disrupted" in c["text"].lower() and "active_event_ids=[]" not in c["text"].lower()]
            parts = []
            if public_cards:
                parts.append("第一层是 public/witness report，状态是 tentative、confidence/source reliability 较低")
            if official_cards:
                parts.append("第二层是 official update/confirmation，状态是 supported、confidence/source reliability 更高，并支持或确认早先的 public claim")
            if route_active_cards:
                parts.append("按当前 evidence，路线事件仍在有效窗口内并作为 active route disruption 处理")
            elif route_baseline_cards:
                parts.append("按当前 evidence，路线扰动已经过期或恢复 baseline；它是历史信息，不应作为当前 active route hard constraint")
            return "我能区分来源与时间有效性：" + "；".join(parts or ["相关信息来自 evidence cards，但来源分层不完整"]) + "。", cited

        if question_type in {"key_messages", "route_disruption"}:
            useful = unique_cards(claim_cards + route_cards + availability_cards)
            if not useful:
                return "我不知道有可引用的关键消息或道路事件；给定 evidence cards 中没有相关 claim、route 或 event。", cited
            for card in useful[:3]:
                add(card)
            return "我知道的关键消息是：" + "；".join(card["text"] for card in useful[:3]) + "。", cited
        if question_type == "next_task":
            if task_cards:
                add(task_cards[0])
                return task_cards[0]["text"] + " 我会优先处理这个任务。", cited
            return "我不知道下一项任务；evidence cards 中没有 next task。", cited
        if question_type == "why_decision":
            decisions = [c for c in cards if c["card_id"].startswith("card_decision_")]
            drilldowns = [c for c in cards if c["card_id"].startswith("card_decision_drilldown_")]
            useful = unique_cards(decisions[-2:] + drilldowns[-2:] + route_cards[:2] + availability_cards[:1])
            if not useful:
                return "我不知道最近决策原因；给定 evidence cards 中没有相关决策或路线证据。", cited
            for card in useful:
                add(card)
            return "最近决策依据是：" + "；".join(card["text"] for card in useful) + "。", cited
        if question_type in {"backup_help", "coordination_status"}:
            if backup_cards:
                add(backup_cards[0])
                return backup_cards[0]["text"] + " 这是当前可引用的协调/备援依据。", cited
            return "我不知道可以找谁交接；evidence cards 中没有可用 backup 信息。", cited
        if question_type == "claim_belief":
            useful = unique_cards(claim_cards[:1] + availability_cards[:1])
            if useful:
                for card in useful:
                    add(card)
                return "我的 claim/belief 状态是：" + "；".join(card["text"] for card in useful), cited
            return "我不知道相关 claim；evidence cards 中没有 claim belief。", cited
        if question_type == "responsibility":
            if task_cards:
                add(task_cards[0])
                return "当前责任与任务相关：" + task_cards[0]["text"], cited
            return "我不知道显式责任链；evidence cards 中没有 responsibility。", cited
        return "我不知道；给定 evidence cards 不足以回答这个问题。", cited

    def interview_llm(self, simulation: Any, agent_id: str, question: str | None = None) -> dict[str, Any]:
        agent_id = resolve_agent_id(agent_id, simulation.agents)
        question = question or self.DEFAULT_QUESTIONS[0]
        rule_payload = self.interview(simulation, agent_id, question)
        question_type = self.classify_question(question)
        cards = self.collect_evidence_cards(simulation, agent_id, question, question_type)
        answer, cited_card_ids = self._answer_from_cards(question_type, cards)
        cited_node_ids: list[str] = []
        cited_edge_ids: list[str] = []
        cited_trace_rows: list[dict[str, Any]] = []
        card_by_id = {card["card_id"]: card for card in cards}
        for cid in cited_card_ids:
            card = card_by_id.get(cid, {})
            cited_node_ids.extend([nid for nid in card.get("node_ids", []) if nid])
            cited_edge_ids.extend([eid for eid in card.get("edge_ids", []) if eid])
            cited_trace_rows.extend(card.get("trace_rows", []))
        hallucination_flags: list[str] = []
        if question_type in {"key_messages", "route_disruption"} and "我知道" in answer and not (cited_node_ids or cited_trace_rows):
            hallucination_flags.append("answer_claims_knowledge_without_citations")
        return {
            "agent_id": agent_id,
            "question": question,
            "rule_audit_answer": rule_payload.get("answer", ""),
            "llm_graph_state_answer": answer,
            "question_type": question_type,
            "evidence_cards": cards,
            "cited_card_ids": cited_card_ids,
            "cited_node_ids": list(dict.fromkeys(cited_node_ids)),
            "cited_edge_ids": list(dict.fromkeys(cited_edge_ids)),
            "cited_trace_rows": cited_trace_rows[:8],
            "hallucination_flags": hallucination_flags,
            "future_leakage_flags": [],
            "limitations": [
                "Graph-state interview answers are restricted to the materialized evidence cards.",
                "When no card supports a claim, the answer says it does not know instead of inventing facts.",
                "External LLM calls are optional; this implementation uses deterministic graph-state answer generation unless a future provider hook is configured.",
            ],
        }
