"""Enhanced interview audit for KGC-ABM v5.

This module extends :mod:`kgc_abm.developer.interview` without breaking the
existing :class:`AgentInterviewer` API. It adds:

* a finer-grained question-type classifier with both English and Chinese
  vocabulary, designed to stop classifying "今天接 Ava" as ``route_disruption``;
* dedicated evidence collectors for backup roles, dual roles, family
  responsibility and staff role - the cases the v3 prompt called out as the
  weak points of the v4 baseline;
* a typed :class:`EvidenceCard` dataclass that carries node ids, edge ids and
  trace references, so downstream consumers can render a citation without
  invoking the LLM;
* a :class:`InterviewAuditor` that produces the rich record format described
  in the v3 prompt section B.4, including ``grounding_status``,
  ``hallucination_flags``, ``missing_expected_evidence``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

from kgc_abm.utils import resolve_agent_id


# ---------------------------------------------------------------------------
# Question type classifier
# ---------------------------------------------------------------------------

# The order matters: the most specific patterns must win first. ``backup_role``
# must beat ``backup_help``; ``staff_role`` must beat ``responsibility``;
# ``route_disruption`` must only fire on explicit transport vocabulary.
QUESTION_TYPE_PATTERNS: list[tuple[str, list[str]]] = [
    (
        "claim_source",
        [
            r"消息来源", r"信息来源", r"是谁说的", r"谁告诉你", r"source of (the|this) (claim|message)",
            r"who told you", r"where did you hear",
        ],
    ),
    (
        "route_disruption",
        [
            r"\bdisruption\b", r"\bblocked\b", r"\bdetour\b", r"\bcongestion\b", r"\bcrash\b",
            r"\broad work\b", r"\btraffic jam\b", r"\bdelay on (the|this) route\b",
            r"路况", r"堵车", r"封路", r"路线事件", r"道路施工", r"路被堵", r"路线变更", r"绕路",
        ],
    ),
    (
        "backup_role",
        [
            r"backup (for|of)", r"作为.*backup", r"作为.*备援", r"作为.*替补",
            r"是否.*backup", r"as (a|the) backup", r"备援的角色", r"替谁接",
            r"你.*backup", r"会不会替.*接", r"你能否替",
        ],
    ),
    (
        "child_pickup_responsibility",
        [
            r"接.*(孩子|child|kid|son|daughter)", r"pickup (kid|child|ava|leo|eli|nila|zoe|yusuf|ines|mina|son|daughter)",
            r"接送(孩子|ava|leo|eli|nila|zoe|yusuf|ines|mina)",
            r"孩子接送", r"接 .* 放学", r"放学接", r"school pickup", r"校门口接",
        ],
    ),
    (
        "backup_help",
        [
            r"找谁帮忙", r"谁能帮你", r"who can help", r"backup", r"协调", r"交接",
            r"handoff", r"who would you ask", r"找谁交接",
        ],
    ),
    (
        "staff_role",
        [
            r"在学校.*(职责|责任|工作|做什么)", r"at (the )?school .*(role|duty|responsibility)",
            r"staff role", r"作为.*员工", r"老师", r"作为.*护士", r"在.*工作", r"上班.*职责",
            r"work shift", r"shift", r"班次",
        ],
    ),
    (
        "routine_responsibility",
        [
            r"日常责任", r"惯常.*责任", r"routine (responsibility|duty)",
            r"惯例", r"惯常",
        ],
    ),
    (
        "current_plan",
        [
            r"今天(.*)?(要做|做什么|计划)", r"接下来", r"next", r"下一步", r"what (will|are) you doing next",
            r"current plan", r"计划是",
        ],
    ),
    (
        "future_plan",
        [
            r"待会|稍后|稍候|稍迟|past .* afternoon|later today",
            r"future plan", r"再过.*小时", r"deadline",
        ],
    ),
    (
        "memory_recall",
        [
            r"今天到目前为止", r"已经完成", r"past_recall", r"已经做了",
            r"so far today", r"have you done", r"have you completed",
        ],
    ),
    (
        "coordination_status",
        [
            r"协调状态", r"coordination (status|episode)", r"已经委托", r"已经请求",
            r"已发出.*请求", r"是否.*同意.*帮", r"do you agree to help",
        ],
    ),
    (
        "location_status",
        [
            r"你现在(在哪|在何处)", r"current (place|location)", r"你在哪里",
        ],
    ),
    (
        "why_decision",
        [
            r"为什么", r"\bwhy\b", r"\bdecision\b", r"决定", r"理由",
        ],
    ),
    (
        "claim_source",
        [r"claim_source"],
    ),
]


def classify_question_type(question: str) -> str:
    """Rule-based classifier; deterministic, language-agnostic and offline."""

    q = (question or "").strip()
    if not q:
        return "unknown"
    q_lower = q.lower()
    for label, patterns in QUESTION_TYPE_PATTERNS:
        for pat in patterns:
            if re.search(pat, q_lower):
                return label
    return "unknown"


# ---------------------------------------------------------------------------
# Evidence card schema
# ---------------------------------------------------------------------------


@dataclass
class EvidenceCard:
    card_id: str
    title: str
    text: str
    node_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    trace_refs: list[dict[str, Any]] = field(default_factory=list)
    evidence_type: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_card(
    *,
    card_id: str,
    title: str,
    text: str,
    evidence_type: str,
    node_ids: Iterable[str] | None = None,
    edge_ids: Iterable[str] | None = None,
    trace_refs: Iterable[Mapping[str, Any]] | None = None,
    confidence: float = 0.0,
) -> EvidenceCard:
    return EvidenceCard(
        card_id=card_id,
        title=title,
        text=text,
        node_ids=[nid for nid in (node_ids or []) if nid],
        edge_ids=[eid for eid in (edge_ids or []) if eid],
        trace_refs=[dict(item) for item in (trace_refs or [])],
        evidence_type=evidence_type,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Helpers for graph access
# ---------------------------------------------------------------------------


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _agent_household_id(simulation: Any, agent_id: str) -> str | None:
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return None
    hid = getattr(agent, "household_id", None)
    if hid:
        return hid
    # try graph BELONGS_TO_HOUSEHOLD edge
    try:
        for edge in simulation.graph.find_edges(source=agent_id):
            if edge.type in {"HOUSEHOLD_MEMBER_OF", "BELONGS_TO_HOUSEHOLD"}:
                return edge.target
    except Exception:
        pass
    return None


def _household_members(simulation: Any, household_id: str) -> list[str]:
    members: list[str] = []
    if not household_id:
        return members
    try:
        for edge in simulation.graph.find_edges(target=household_id):
            if edge.type in {"HOUSEHOLD_MEMBER_OF", "BELONGS_TO_HOUSEHOLD"}:
                members.append(edge.source)
    except Exception:
        pass
    return list(dict.fromkeys(members))


# ---------------------------------------------------------------------------
# Evidence collectors
# ---------------------------------------------------------------------------


def collect_backup_role_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    """Return cards explaining when ``agent_id`` could be a backup caregiver."""

    cards: list[EvidenceCard] = []
    try:
        scenario_raw = simulation.scenario_runtime.raw
    except Exception:
        scenario_raw = {}
    responsibilities = list(scenario_raw.get("responsibilities", []) or [])
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return cards
    # 1. Direct backup_agent_ids matches in scenario yaml.
    for resp in responsibilities:
        backups = list(resp.get("backup_agent_ids") or [])
        if agent_id in backups:
            primary = resp.get("primary_agent_id", "")
            beneficiary = resp.get("beneficiary_id", "")
            cards.append(_make_card(
                card_id=f"card_backup_role_{resp['id']}_{agent_id}",
                title="Backup responsibility",
                text=(
                    f"{agent_id} is listed as a backup for {resp.get('name')} "
                    f"(primary={primary}, beneficiary={beneficiary})."
                ),
                evidence_type="backup_role",
                node_ids=[agent_id, resp["id"], primary, beneficiary],
                confidence=0.95,
            ))
    # 2. Graph BACKUP_FOR edges (defensive, in case the scenario omitted them).
    try:
        for edge in simulation.graph.find_edges(source=agent_id):
            if edge.type in {"BACKUP_FOR", "CAN_REPLACE", "STANDS_IN_FOR"}:
                cards.append(_make_card(
                    card_id=f"card_backup_edge_{edge.source}_{edge.target}",
                    title="Backup edge",
                    text=f"Graph edge {edge.type}: {edge.source} -> {edge.target}.",
                    evidence_type="backup_role",
                    node_ids=[edge.source, edge.target],
                    edge_ids=[f"{edge.type}:{edge.source}->{edge.target}"],
                    confidence=0.85,
                ))
    except Exception:
        pass
    # 3. Household / partner / parent edges - context for why this agent is plausible.
    hid = _agent_household_id(simulation, agent_id)
    if hid:
        cards.append(_make_card(
            card_id=f"card_household_{agent_id}",
            title="Household membership",
            text=f"{agent_id} is a household member of {hid}; household members of {hid}: {_household_members(simulation, hid)}.",
            evidence_type="household_relation",
            node_ids=[agent_id, hid] + _household_members(simulation, hid),
            confidence=0.9,
        ))
    try:
        for edge in simulation.graph.find_edges(source=agent_id):
            if edge.type in {"PARTNER_OF", "PARENT_OF"}:
                cards.append(_make_card(
                    card_id=f"card_relation_{edge.type}_{edge.source}_{edge.target}",
                    title=f"Family edge {edge.type}",
                    text=f"{edge.source} {edge.type} {edge.target}.",
                    evidence_type="household_relation",
                    node_ids=[edge.source, edge.target],
                    edge_ids=[f"{edge.type}:{edge.source}->{edge.target}"],
                    confidence=0.92,
                ))
    except Exception:
        pass
    # 4. available_backups_for_task: which currently-pending tasks would call on me?
    try:
        for task_id, task_state in getattr(simulation, "task_timing", {}).items():
            if task_state.get("status") in {"completed", "failed"}:
                continue
            owner = task_state.get("owner_agent_id") or task_state.get("primary_agent_id")
            if owner == agent_id:
                continue
            # Find scenario responsibility row.
            for resp in responsibilities:
                if resp.get("id") == task_state.get("responsibility_id") and agent_id in (resp.get("backup_agent_ids") or []):
                    cards.append(_make_card(
                        card_id=f"card_pending_backup_task_{task_id}",
                        title="Pending pickup the agent could back up",
                        text=(
                            f"Task {task_id} ({task_state.get('task_name')}) is owned by {owner}; "
                            f"{agent_id} is a registered backup for it."
                        ),
                        evidence_type="task_trace",
                        node_ids=[task_id, owner, agent_id],
                        trace_refs=[{"trace": "task_timing_trace", "task_id": task_id}],
                        confidence=0.8,
                    ))
                    break
    except Exception:
        pass
    return cards


def collect_dual_role_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    """Return staff + family + responsibility cards when both apply."""

    cards: list[EvidenceCard] = []
    cards.extend(collect_staff_role_evidence(simulation, agent_id))
    cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
    cards.extend(collect_backup_role_evidence(simulation, agent_id))
    return cards


def collect_staff_role_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    cards: list[EvidenceCard] = []
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return cards
    work_facility = getattr(agent, "work_facility_id", None) or getattr(agent, "work_place", None)
    role_tags = list(getattr(agent, "role_tags", []) or [])
    archetype = getattr(agent, "archetype", "") or getattr(agent, "agent_archetype", "")
    if work_facility:
        cards.append(_make_card(
            card_id=f"card_staff_facility_{agent_id}",
            title="Work facility",
            text=f"{agent_id} works at facility {work_facility}; archetype={archetype}; role_tags={role_tags}.",
            evidence_type="staff_role",
            node_ids=[agent_id, work_facility],
            confidence=0.9,
        ))
    # Pull WorkShift node if present.
    try:
        for edge in simulation.graph.find_edges(source=agent_id):
            if edge.type in {"HAS_SHIFT", "WORKS_AT", "ASSIGNED_TO"}:
                target_node = simulation.graph.nodes.get(edge.target)
                if target_node is not None:
                    props = getattr(target_node, "properties", {}) or {}
                    shift_start = props.get("shift_start") or ""
                    shift_end = props.get("shift_end") or ""
                    role = props.get("role") or ""
                    # v5.1 repair: don't emit "shift=None-None" weak cards.
                    # Only include shift markers that actually carry data.
                    parts = [f"{agent_id} {edge.type} {edge.target}"]
                    if shift_start or shift_end:
                        parts.append(f"shift={shift_start}-{shift_end}")
                    if role:
                        parts.append(f"role={role}")
                    if len(parts) == 1:
                        # Edge exists but no usable data; skip card to avoid clutter.
                        continue
                    cards.append(_make_card(
                        card_id=f"card_shift_{edge.target}",
                        title="Work shift / staff assignment",
                        text="; ".join(parts) + ".",
                        evidence_type="staff_role",
                        node_ids=[agent_id, edge.target],
                        edge_ids=[f"{edge.type}:{edge.source}->{edge.target}"],
                        confidence=0.85,
                    ))
    except Exception:
        pass
    return cards


def collect_family_responsibility_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    cards: list[EvidenceCard] = []
    try:
        scenario_raw = simulation.scenario_runtime.raw
    except Exception:
        scenario_raw = {}
    for resp in scenario_raw.get("responsibilities", []) or []:
        if resp.get("primary_agent_id") == agent_id:
            cards.append(_make_card(
                card_id=f"card_primary_{resp['id']}",
                title="Primary family responsibility",
                text=(
                    f"{agent_id} is the primary owner of {resp.get('name')} "
                    f"(beneficiary={resp.get('beneficiary_id')}, criticality={resp.get('criticality')}); "
                    f"task window {resp.get('task_template', {}).get('earliest_start')}-{resp.get('task_template', {}).get('latest_finish')}."
                ),
                evidence_type="responsibility",
                node_ids=[agent_id, resp["id"], resp.get("beneficiary_id")],
                confidence=0.95,
            ))
    hid = _agent_household_id(simulation, agent_id)
    if hid:
        cards.append(_make_card(
            card_id=f"card_household_{agent_id}",
            title="Household",
            text=f"{agent_id} is a member of household {hid}.",
            evidence_type="household_relation",
            node_ids=[agent_id, hid],
            confidence=0.9,
        ))
    return cards


def collect_route_disruption_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    cards: list[EvidenceCard] = []
    # Active route events.
    try:
        for event_id, event in getattr(simulation, "event_manager").events.items():
            state = _safe_attr(event, "state", event)
            etype = _safe_attr(state, "event_type", "")
            if etype in {"route_disruption", "developer_route_event", "developer_compound_event"}:
                route_ids = list(_safe_attr(state, "route_ids", []) or [])
                cards.append(_make_card(
                    card_id=f"card_route_event_{event_id}",
                    title="Route event",
                    text=(
                        f"Event {event_id} ({_safe_attr(state, 'name')}) "
                        f"affects routes {route_ids}, severity={_safe_attr(state, 'severity')}, "
                        f"window={_safe_attr(state, 'starts_at')}-{_safe_attr(state, 'ends_at')}."
                    ),
                    evidence_type="route",
                    node_ids=[event_id, *route_ids],
                    confidence=0.95,
                ))
    except Exception:
        pass
    return cards


def collect_communication_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    cards: list[EvidenceCard] = []
    try:
        msgs = list(simulation.communication.messages.values())
    except Exception:
        msgs = []
    for msg in msgs:
        if agent_id != msg.sender_id and agent_id not in msg.recipient_ids and agent_id not in msg.delivered_to:
            continue
        cards.append(_make_card(
            card_id=f"card_msg_{msg.message_id}",
            title=f"{msg.message_type}",
            text=(
                f"{msg.message_type} on {msg.created_at} from {msg.sender_id} "
                f"to {msg.recipient_ids or msg.channel_id}: {msg.text[:160]}"
            ),
            evidence_type="communication",
            node_ids=[msg.message_id, msg.sender_id, *msg.recipient_ids],
            confidence=0.85,
        ))
    return cards


def _agent_tasks_with_window(simulation: Any, agent_id: str) -> list[dict[str, Any]]:
    """Return a list of structured task dicts for the agent, including
    delegated tasks that landed on this agent's plan via handoff.
    """

    out: list[dict[str, Any]] = []
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return out
    for task in getattr(agent, "daily_tasks", []) or []:
        out.append({
            "task_id": getattr(task, "task_id", ""),
            "name": getattr(task, "name", ""),
            "task_type": getattr(task, "task_type", ""),
            "status": getattr(task, "status", ""),
            "earliest_start": getattr(task, "earliest_start", ""),
            "latest_finish": getattr(task, "latest_finish", ""),
            "destination_place": getattr(task, "destination_place", "") or getattr(task, "place_id", ""),
            "beneficiary_id": getattr(task, "beneficiary_id", ""),
            "responsibility_id": getattr(task, "responsibility_id", ""),
            "source_task_id": getattr(task, "source_task_id", "") or "",
            "delegated_to": getattr(task, "delegated_to", "") or "",
        })
    return out


def collect_current_plan_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    """Return cards focused on what the agent is doing **right now** and **next**.

    v5.1 repair: the previous interview audit answered ``current_plan``
    questions with household + responsibility evidence, which is *context*
    for the answer, not the answer itself. This collector explicitly
    surfaces (a) the active task, (b) the next pending task in chronological
    order, and (c) immediate deadlines.
    """

    cards: list[EvidenceCard] = []
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return cards
    now_iso = ""
    try:
        now_iso = simulation.world.current_time_iso()
    except Exception:
        pass
    active_id = getattr(agent, "active_task_id", "") or ""
    tasks = _agent_tasks_with_window(simulation, agent_id)

    # Sort by earliest_start so we can identify the next pending task.
    def _sort_key(t: dict[str, Any]) -> str:
        return str(t.get("earliest_start") or t.get("latest_finish") or "")

    tasks_sorted = sorted(tasks, key=_sort_key)
    active_task = next((t for t in tasks_sorted if t["task_id"] == active_id), None)
    next_pending = next(
        (
            t for t in tasks_sorted
            if t["status"] in {"pending", "in_progress", "coordination_pending"}
            and (not now_iso or str(t.get("earliest_start") or "") >= now_iso or t["task_id"] == active_id)
        ),
        None,
    )

    if active_task is not None:
        cards.append(_make_card(
            card_id=f"card_active_task_{active_task['task_id']}",
            title="Active task right now",
            text=(
                f"{agent_id} is currently working on '{active_task['name']}' "
                f"(task_id={active_task['task_id']}, type={active_task['task_type']}, "
                f"status={active_task['status']}); window "
                f"{active_task['earliest_start']}-{active_task['latest_finish']}, "
                f"destination={active_task['destination_place']}."
            ),
            evidence_type="current_task",
            node_ids=[agent_id, active_task["task_id"]],
            confidence=0.95,
        ))
    if next_pending is not None and (active_task is None or next_pending["task_id"] != active_task["task_id"]):
        cards.append(_make_card(
            card_id=f"card_next_task_{next_pending['task_id']}",
            title="Next pending task",
            text=(
                f"Next pending task for {agent_id} is '{next_pending['name']}' "
                f"(task_id={next_pending['task_id']}, type={next_pending['task_type']}, "
                f"status={next_pending['status']}); window "
                f"{next_pending['earliest_start']}-{next_pending['latest_finish']}, "
                f"destination={next_pending['destination_place']}, "
                f"beneficiary={next_pending['beneficiary_id']}."
            ),
            evidence_type="current_task",
            node_ids=[agent_id, next_pending["task_id"]],
            confidence=0.9,
        ))
    if active_task is None and next_pending is None and tasks_sorted:
        # Fall back to the chronologically first task today.
        first = tasks_sorted[0]
        cards.append(_make_card(
            card_id=f"card_first_task_{first['task_id']}",
            title="First task on today's plan",
            text=(
                f"First scheduled task for {agent_id} today is '{first['name']}' "
                f"(task_id={first['task_id']}, type={first['task_type']}); window "
                f"{first['earliest_start']}-{first['latest_finish']}, "
                f"destination={first['destination_place']}."
            ),
            evidence_type="current_task",
            node_ids=[agent_id, first["task_id"]],
            confidence=0.85,
        ))
    return cards


def collect_future_plan_evidence(simulation: Any, agent_id: str) -> list[EvidenceCard]:
    """Return cards for upcoming tasks, deadlines, coordination commitments."""

    cards: list[EvidenceCard] = []
    agent = simulation.agents.get(agent_id)
    if agent is None:
        return cards
    now_iso = ""
    try:
        now_iso = simulation.world.current_time_iso()
    except Exception:
        pass
    tasks = _agent_tasks_with_window(simulation, agent_id)

    def _sort_key(t: dict[str, Any]) -> str:
        return str(t.get("earliest_start") or t.get("latest_finish") or "")

    upcoming = [
        t for t in sorted(tasks, key=_sort_key)
        if t["status"] in {"pending", "coordination_pending", "in_progress"}
        and (not now_iso or str(t.get("earliest_start") or "") >= now_iso or t["status"] == "in_progress")
    ]
    for t in upcoming[:3]:
        cards.append(_make_card(
            card_id=f"card_future_task_{t['task_id']}",
            title="Upcoming task",
            text=(
                f"Upcoming task '{t['name']}' (task_id={t['task_id']}, "
                f"type={t['task_type']}); window "
                f"{t['earliest_start']}-{t['latest_finish']}, "
                f"destination={t['destination_place']}, "
                f"beneficiary={t['beneficiary_id']}."
            ),
            evidence_type="future_task",
            node_ids=[agent_id, t["task_id"]],
            confidence=0.9,
        ))
    # Coordination commitments where this agent is the target (i.e. someone
    # asked them to back up) -- these are also "future plan" content.
    try:
        for row in getattr(simulation, "coordination_trace", []) or []:
            if row.get("target_id") != agent_id:
                continue
            if row.get("trigger_type") not in {"coordination_request", "coordination_response", "handoff"}:
                continue
            if row.get("new_status") in {"accepted", "committed"}:
                cards.append(_make_card(
                    card_id=f"card_commitment_{row.get('coordination_id', '')}",
                    title="Accepted coordination commitment",
                    text=(
                        f"{agent_id} accepted coordination {row.get('coordination_id')} "
                        f"for task '{row.get('task_name')}' from {row.get('requester_id')} "
                        f"(deadline={row.get('deadline')})."
                    ),
                    evidence_type="future_task",
                    node_ids=[agent_id, str(row.get("task_id") or ""), str(row.get("coordination_id") or "")],
                    confidence=0.92,
                ))
    except Exception:
        pass
    return cards


def _dedup_cards(cards: list[EvidenceCard]) -> list[EvidenceCard]:
    """Deduplicate evidence cards by (evidence_type, sorted node_ids tuple, text).

    v5.1 repair: collectors are layered (e.g. a backup question pulls
    backup_role + household + communication evidence) so the same node
    referenced twice would otherwise produce duplicate cards.
    """

    seen: set[tuple] = set()
    out: list[EvidenceCard] = []
    for card in cards:
        key = (card.evidence_type, tuple(sorted(card.node_ids)), card.text[:200])
        if key in seen:
            continue
        seen.add(key)
        out.append(card)
    return out


# ---------------------------------------------------------------------------
# Main auditor
# ---------------------------------------------------------------------------


@dataclass
class InterviewAuditRecord:
    agent_id: str
    agent_name: str
    question: str
    question_type: str
    answer: str
    evidence_cards: list[dict[str, Any]]
    cited_node_ids: list[str]
    cited_edge_ids: list[str]
    cited_trace_rows: list[dict[str, Any]]
    quality_flags: list[str]
    hallucination_flags: list[str]
    grounding_status: str
    missing_expected_evidence: list[str]
    memory_mode: str = "graph"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InterviewAuditor:
    """Rule-grounded interview auditor used by the ``interview-audit`` CLI."""

    def __init__(self, memory_mode: str = "graph") -> None:
        if memory_mode != "graph":
            raise ValueError("KGC-ABM core supports only graph memory mode.")
        self.memory_mode = memory_mode

    def collect_evidence(self, simulation: Any, agent_id: str, question_type: str) -> list[EvidenceCard]:
        cards: list[EvidenceCard] = []
        if question_type == "backup_role":
            cards.extend(collect_backup_role_evidence(simulation, agent_id))
        elif question_type in {"staff_role"}:
            cards.extend(collect_staff_role_evidence(simulation, agent_id))
            cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
        elif question_type in {"routine_responsibility", "child_pickup_responsibility"}:
            cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
            cards.extend(collect_backup_role_evidence(simulation, agent_id))
        elif question_type == "route_disruption":
            cards.extend(collect_route_disruption_evidence(simulation, agent_id))
        elif question_type == "claim_source":
            cards.extend(collect_communication_evidence(simulation, agent_id))
        elif question_type in {"backup_help", "coordination_status"}:
            cards.extend(collect_backup_role_evidence(simulation, agent_id))
            cards.extend(collect_communication_evidence(simulation, agent_id))
        elif question_type == "current_plan":
            # v5.1 repair: prioritise current/next task evidence; fall back to
            # responsibility cards as auxiliary context only.
            cards.extend(collect_current_plan_evidence(simulation, agent_id))
            cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
        elif question_type == "future_plan":
            cards.extend(collect_future_plan_evidence(simulation, agent_id))
            cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
        else:
            # General question: pull a broad context bundle, but lead with
            # current task evidence so the answer is anchored on "what the
            # agent is doing right now".
            cards.extend(collect_current_plan_evidence(simulation, agent_id))
            cards.extend(collect_family_responsibility_evidence(simulation, agent_id))
            cards.extend(collect_staff_role_evidence(simulation, agent_id))
            cards.extend(collect_backup_role_evidence(simulation, agent_id))
            cards.extend(collect_route_disruption_evidence(simulation, agent_id))
        return _dedup_cards(cards)

    def expected_evidence_types(self, question_type: str) -> list[str]:
        return {
            "backup_role": ["backup_role", "household_relation"],
            "staff_role": ["staff_role"],
            "child_pickup_responsibility": ["responsibility"],
            "routine_responsibility": ["responsibility"],
            "route_disruption": ["route"],
            "claim_source": ["communication"],
            "coordination_status": ["communication", "backup_role"],
            "backup_help": ["backup_role"],
            "current_plan": ["current_task"],
            "future_plan": ["future_task"],
        }.get(question_type, [])

    def _format_current_plan_lead(self, cards: list[EvidenceCard], agent_name: str) -> str:
        """Return the lead sentence(s) that directly answer 'what next?'.

        Pulls from current_task / future_task cards if available.
        """

        active = next((c for c in cards if c.evidence_type == "current_task" and "Active" in c.title), None)
        nxt = next((c for c in cards if c.evidence_type == "current_task" and "Next" in c.title), None)
        first = next((c for c in cards if c.evidence_type == "current_task" and "First" in c.title), None)
        bits: list[str] = []
        if active is not None:
            bits.append(f"我现在正在做的任务: {active.text}")
        if nxt is not None:
            bits.append(f"我接下来要做的任务: {nxt.text}")
        if not bits and first is not None:
            bits.append(f"我今天计划中的第一个任务: {first.text}")
        if not bits:
            return ""
        return "(" + agent_name + " 当前/下一步) " + " | ".join(bits)

    def _format_future_plan_lead(self, cards: list[EvidenceCard], agent_name: str) -> str:
        future = [c for c in cards if c.evidence_type == "future_task"]
        if not future:
            return ""
        bits = [f"- {c.title}: {c.text}" for c in future[:3]]
        return f"({agent_name} 未来计划) 接下来三个任务/承诺:\n" + "\n".join(bits)

    def synthesize_answer(self, simulation: Any, agent_id: str, question: str, question_type: str, cards: list[EvidenceCard]) -> str:
        """Deterministic summarizer that quotes only the provided cards.

        v5.1 repair: for ``current_plan`` / ``future_plan`` questions we
        lead with a sentence that directly answers "what are you doing
        next?" before the evidence bullet list. For other question types
        we keep the legacy bullet format but also dedupe the cards.
        """

        agent = simulation.agents.get(agent_id)
        agent_name = getattr(agent, "name", agent_id) if agent else agent_id
        if not cards:
            return f"我不知道。{agent_name} 当前没有可引用的图证据回答这个问题。"

        # Lead with a direct answer for plan-type questions.
        lead = ""
        if question_type == "current_plan":
            lead = self._format_current_plan_lead(cards, agent_name)
        elif question_type == "future_plan":
            lead = self._format_future_plan_lead(cards, agent_name)
        elif question_type == "backup_role":
            backup = [c for c in cards if c.evidence_type == "backup_role"]
            if backup:
                lead = f"({agent_name} 的 backup 角色) " + backup[0].text
        elif question_type == "routine_responsibility":
            resp = [c for c in cards if c.evidence_type == "responsibility"]
            if resp:
                lead = f"({agent_name} 的日常责任) " + resp[0].text

        bullets = [f"- ({card.card_id}) {card.text}" for card in cards[:6]]
        body = "基于以下证据：\n" + "\n".join(bullets)
        if lead:
            return lead + "\n\n" + body
        return body

    def audit(self, simulation: Any, agent_id: str, question: str) -> InterviewAuditRecord:
        try:
            agent_id = resolve_agent_id(agent_id, simulation.agents)
        except KeyError:
            pass
        agent = simulation.agents.get(agent_id)
        agent_name = getattr(agent, "name", agent_id) if agent else agent_id
        question_type = classify_question_type(question)
        cards = self.collect_evidence(simulation, agent_id, question_type)
        answer = self.synthesize_answer(simulation, agent_id, question, question_type, cards)
        cited_nodes: list[str] = []
        cited_edges: list[str] = []
        cited_traces: list[dict[str, Any]] = []
        for card in cards:
            cited_nodes.extend(card.node_ids)
            cited_edges.extend(card.edge_ids)
            cited_traces.extend(card.trace_refs)
        # Dedup keeping order.
        cited_nodes = list(dict.fromkeys(cited_nodes))
        cited_edges = list(dict.fromkeys(cited_edges))
        # Quality flags.
        quality_flags: list[str] = []
        hallucination_flags: list[str] = []
        if not cards:
            quality_flags.append("no_evidence_cards")
        expected_types = set(self.expected_evidence_types(question_type))
        actual_types = {c.evidence_type for c in cards}
        missing = sorted(expected_types - actual_types)
        if missing:
            quality_flags.append("missing_expected_evidence")
        # Grounding status.
        if not cards:
            grounding_status = "unsupported"
        elif missing:
            grounding_status = "partially_grounded"
        else:
            grounding_status = "grounded"
        return InterviewAuditRecord(
            agent_id=agent_id,
            agent_name=agent_name,
            question=question,
            question_type=question_type,
            answer=answer,
            evidence_cards=[c.to_dict() for c in cards],
            cited_node_ids=cited_nodes,
            cited_edge_ids=cited_edges,
            cited_trace_rows=cited_traces,
            quality_flags=quality_flags,
            hallucination_flags=hallucination_flags,
            grounding_status=grounding_status,
            missing_expected_evidence=missing,
            memory_mode=self.memory_mode,
        )
