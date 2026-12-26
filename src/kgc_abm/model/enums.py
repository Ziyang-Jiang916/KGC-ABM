from __future__ import annotations

from enum import Enum


class DecisionType(str, Enum):
    DAILY_PLANNING = "daily_planning"
    PLAN_REVISION = "plan_revision"
    BELIEF_REVISION = "belief_revision"
    COORDINATION_REQUEST = "coordination_request"
    COORDINATION_RESPONSE = "coordination_response"
    PICKUP_CONFLICT_RESOLUTION = "pickup_conflict_resolution"
    ROUTE_CHOICE = "route_choice"
    CLAIM_RESPONSE = "claim_response"
    ROUTINE_TASK_ACTION = "routine_task_action"
    BLOCKED_INTENT_RECOVERY = "blocked_intent_recovery"
    CONSTRAINT_RESOLUTION = "constraint_resolution"
    COMMUNICATION = "communication"
    REFLECTION = "reflection"
    NO_OP = "no_op"


class ActionKind(str, Enum):
    WAIT = "wait"
    TRAVEL = "travel"
    REVISE_PLAN = "revise_plan"
    REQUEST_BACKUP = "request_backup"
    RESPOND_COORDINATION = "respond_coordination"
    SEND_DIRECT_MESSAGE = "send_direct_message"
    CREATE_PUBLIC_POST = "create_public_post"
    REPOST_MESSAGE = "repost_message"
    UPDATE_BELIEF = "update_belief"
    COMPLETE_TASK = "complete_task"
    RECOVER_AFTER_MISSED_DEADLINE = "recover_after_missed_deadline"
    REFLECT = "reflect"


class ClaimStatus(str, Enum):
    FRESH = "fresh"
    TENTATIVE = "tentative"
    SUPPORTED = "supported"
    CONTESTED = "contested"
    DISPUTED = "disputed"  # backward-compatible alias used by v1 traces
    CORRECTED = "corrected"
    OBSOLETE = "obsolete"
    ARCHIVED = "archived"


class CoordinationAcceptance(str, Enum):
    PENDING = "pending"
    TRIGGERED = "triggered"
    PROPOSED = "proposed"
    DELIVERED = "delivered"
    SEEN = "seen"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    IGNORED = "ignored"
    DELEGATED = "delegated"
    FALLBACK_SEARCH = "fallback_search"
    COMMITTED = "committed"
    COMPLETED = "completed"
    FAILED = "failed"
    REFLECTED = "reflected"
    CONSOLIDATED = "consolidated"
    DEFERRED = "deferred"
    ESCALATED = "escalated"


class MessageVisibility(str, Enum):
    PUBLIC = "public"
    PRIVATE = "private"


class SourceType(str, Enum):
    OFFICIAL = "official"
    WITNESS = "witness"
    PERSONAL = "personal"
    COMMUNITY = "community"
    SYSTEM = "system"


class EventSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


NODE_LABELS = {
    "Agent",
    "Household",
    "Organization",
    "Place",
    "Facility",
    "Route",
    "Resource",
    "Task",
    "Obligation",
    "Responsibility",
    "PlanSnapshot",
    "Habit",
    "InformationItem",
    "KnowledgeClaim",
    "Reflection",
    "Event",
    "MessageEpisode",
    "CoordinationEpisode",
    "ConflictEpisode",
    "HandoffEpisode",
    "ReflectionEpisode",
    "CommunicationChannel",
    "GraphDelta",
    "ArchivedMemory",
    "SourceReliabilityProfile",
    "CoordinationPattern",
    "BackupPreference",
    "RouteReliabilityBelief",
    "AgentAvailabilityBelief",
    "AgentStatusBelief",
    "TrustPattern",
    "DecisionEpisode",
    "PublicPost",
    "DirectMessage",
    "Repost",
    "Reply",
}


EDGE_TYPES = {
    "MEMBER_OF",
    "LIVES_WITH",
    "PARENT_OF",
    "PARTNER_OF",
    "WORKS_AT",
    "RESPONSIBLE_FOR",
    "BACKUP_FOR",
    "OBSERVED",
    "BELIEVES",
    "DOUBTS",
    "TRUSTS",
    "USES_IN_PLAN",
    "AWARE_OF",
    "CONTAINS_CLAIM",
    "ASSERTS",
    "REFERS_TO_EVENT",
    "REFERS_TO_ROUTE",
    "REFERS_TO_AGENT",
    "SUPPORTS",
    "CONTRADICTS",
    "CORRECTS",
    "REPOSTS",
    "COMMENTS_ON",
    "FORWARDED_TO",
    "VISIBLE_TO",
    "INITIATES",
    "TARGETS",
    "BENEFITS",
    "REASSIGNS",
    "JUSTIFIES_DELEGATION",
    "TRIGGERS_COORDINATION",
    "RESULTS_IN",
    # project-specific extensions for cleaner modeling
    "LOCATED_AT",
    "CONNECTS_FROM",
    "CONNECTS_TO",
    "ASSIGNED_TO",
    "DERIVED_FROM",
    "SUMMARIZES",
    "RELATED_TO",
    "REQUIRES_ROUTE",
    "ASSOCIATED_WITH",
    "HAS_CHANNEL",
    "OWNS_TASK",
    "PART_OF_PLAN",
    "AFFECTS",
    "EVIDENCES",
    "USES_IN_DECISION",
    "LINKS_TO_COORDINATION",
    "REFLECTS_ON",
    "AFFECTS_BELIEF",
    "UPDATES_TRUST",
    "ROUTE_EXPERIENCE",
    "COORDINATION_LESSON",
    "SUPERSEDED_BY",
    "ARCHIVED_AS",
    "UPDATES_BELIEF",
    "EVIDENCE_FOR_DECISION",
}
