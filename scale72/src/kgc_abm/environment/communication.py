from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgc_abm.graph.overlay import BeliefOverlayManager
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.model.enums import MessageVisibility
from kgc_abm.graph.visibility import VISIBILITY_POLICY_VERSION
from kgc_abm.utils import short_id


@dataclass
class MessageRuntime:
    message_id: str
    message_type: str
    sender_id: str
    channel_id: str | None
    visibility: str
    text: str
    created_at: str
    recipient_ids: list[str] = field(default_factory=list)
    forwarded_from: str | None = None
    reply_to: str | None = None
    claim_id: str | None = None
    evidence_event_id: str | None = None
    source_type: str = "community"
    delivered_to: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "message_type": self.message_type,
            "sender_id": self.sender_id,
            "channel_id": self.channel_id,
            "visibility": self.visibility,
            "text": self.text,
            "created_at": self.created_at,
            "recipient_ids": list(self.recipient_ids),
            "forwarded_from": self.forwarded_from,
            "reply_to": self.reply_to,
            "claim_id": self.claim_id,
            "evidence_event_id": self.evidence_event_id,
            "source_type": self.source_type,
            "delivered_to": list(self.delivered_to),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MessageRuntime":
        return cls(**payload)


class CommunicationManager:
    def __init__(self, graph: PropertyGraph, overlay: BeliefOverlayManager) -> None:
        self.graph = graph
        self.overlay = overlay
        self.messages: dict[str, MessageRuntime] = {}

    def create_public_post(
        self,
        sender_id: str,
        channel_id: str,
        text: str,
        created_at: str,
        source_type: str = "community",
        claim_id: str | None = None,
        event_id: str | None = None,
    ) -> str:
        message_id = short_id("post")
        runtime = MessageRuntime(
            message_id=message_id,
            message_type="PublicPost",
            sender_id=sender_id,
            channel_id=channel_id,
            visibility=MessageVisibility.PUBLIC.value,
            text=text,
            created_at=created_at,
            source_type=source_type,
            claim_id=claim_id,
            evidence_event_id=event_id,
        )
        self.messages[message_id] = runtime
        self._write_message_graph(runtime)
        return message_id

    def create_direct_message(
        self,
        sender_id: str,
        recipient_id: str,
        text: str,
        created_at: str,
        claim_id: str | None = None,
        forwarded_from: str | None = None,
        source_type: str = "personal",
    ) -> str:
        message_id = short_id("dm")
        runtime = MessageRuntime(
            message_id=message_id,
            message_type="DirectMessage",
            sender_id=sender_id,
            channel_id=None,
            visibility=MessageVisibility.PRIVATE.value,
            text=text,
            created_at=created_at,
            recipient_ids=[recipient_id],
            claim_id=claim_id,
            forwarded_from=forwarded_from,
            source_type=source_type,
        )
        self.messages[message_id] = runtime
        self._write_message_graph(runtime)
        return message_id

    def create_repost(
        self,
        sender_id: str,
        channel_id: str,
        original_message_id: str,
        created_at: str,
        text: str | None = None,
    ) -> str:
        original = self.messages[original_message_id]
        message_id = short_id("repost")
        runtime = MessageRuntime(
            message_id=message_id,
            message_type="Repost",
            sender_id=sender_id,
            channel_id=channel_id,
            visibility=MessageVisibility.PUBLIC.value,
            text=text or original.text,
            created_at=created_at,
            claim_id=original.claim_id,
            forwarded_from=original_message_id,
            source_type=original.source_type,
        )
        self.messages[message_id] = runtime
        self._write_message_graph(runtime)
        self.graph.add_edge(message_id, original_message_id, "REPOSTS", {"scope": "world"})
        return message_id

    def deliver_message(self, message_id: str, recipient_ids: list[str]) -> list[str]:
        runtime = self.messages[message_id]
        delivered: list[str] = []
        for recipient_id in recipient_ids:
            if recipient_id in runtime.delivered_to:
                continue
            runtime.delivered_to.append(recipient_id)
            delivered.append(recipient_id)
            if message_id in self.graph.nodes:
                participants = list(dict.fromkeys([runtime.sender_id, *list(runtime.recipient_ids or []), *list(runtime.delivered_to or [])]))
                self.graph.nodes[message_id].properties.update({
                    "delivered_to": list(runtime.delivered_to),
                    "participant_ids": participants,
                    "participants": participants,
                })
            self.graph.add_edge(message_id, recipient_id, "VISIBLE_TO", {"scope": "participant_private" if runtime.visibility == MessageVisibility.PRIVATE.value else "world", "visibility_scope": "participant_private" if runtime.visibility == MessageVisibility.PRIVATE.value else "world", "visibility": runtime.visibility, "sender_agent_id": runtime.sender_id, "recipient_agent_id": recipient_id, "participant_ids": [runtime.sender_id, recipient_id], "visibility_reason": "message delivery visibility edge", "visibility_policy_version": VISIBILITY_POLICY_VERSION, "audit_only": False, "prompt_visible": True})
            self.overlay.aware_of(recipient_id, message_id, confidence=0.75, observed_at=runtime.created_at)
            if runtime.claim_id:
                self.overlay.aware_of(recipient_id, runtime.claim_id, confidence=0.65, observed_at=runtime.created_at)
        return delivered

    def pending_for_agent(self, agent_id: str) -> list[MessageRuntime]:
        return [m for m in self.messages.values() if agent_id in m.recipient_ids and agent_id not in m.delivered_to]

    def visible_public_messages(self) -> list[MessageRuntime]:
        return [m for m in self.messages.values() if m.visibility == MessageVisibility.PUBLIC.value]

    def _write_message_graph(self, runtime: MessageRuntime) -> None:
        node_labels = [runtime.message_type, "InformationItem"]
        participants = list(dict.fromkeys([runtime.sender_id, *list(runtime.recipient_ids or [])]))
        is_private = runtime.visibility == MessageVisibility.PRIVATE.value or runtime.message_type == "DirectMessage"
        visibility_scope = "participant_private" if is_private else "world"
        visibility_reason = (
            "direct message visible only to sender/recipient participants"
            if is_private
            else "public message visible in shared world context"
        )
        self.graph.add_node(
            node_id=runtime.message_id,
            labels=node_labels,
            properties={
                "name": runtime.message_id,
                "message_id": runtime.message_id,
                "text": runtime.text,
                "visibility": runtime.visibility,
                "visibility_scope": visibility_scope,
                "visibility_reason": visibility_reason,
                "visibility_policy_version": VISIBILITY_POLICY_VERSION,
                "audit_only": False,
                "prompt_visible": True,
                "public_private": runtime.visibility,
                "private": is_private,
                "sender_agent_id": runtime.sender_id,
                "recipient_agent_id": runtime.recipient_ids[0] if runtime.recipient_ids else "",
                "recipient_ids": list(runtime.recipient_ids or []),
                "delivered_to": list(runtime.delivered_to or []),
                "participant_ids": participants,
                "participants": participants,
                "owner_agent_id": runtime.sender_id,
                "source_type": runtime.source_type,
                "channel_type": runtime.message_type,
                "repost_count": 0,
                "reply_count": 0,
                "forwarded_from": runtime.forwarded_from,
                "attached_evidence": runtime.evidence_event_id,
                "created_at": runtime.created_at,
            },
        )
        episode_id = short_id("msg_episode")
        self.graph.add_node(
            node_id=episode_id,
            labels=["MessageEpisode", "Event"],
            properties={
                "name": f"MessageEpisode {runtime.message_id}",
                "message_id": runtime.message_id,
                "created_at": runtime.created_at,
                "source_type": runtime.source_type,
            },
        )
        self.graph.add_edge(runtime.sender_id, episode_id, "INITIATES", {"scope": "world"})
        self.graph.add_edge(episode_id, runtime.message_id, "RESULTS_IN", {"scope": "world"})
        if runtime.channel_id:
            self.graph.add_edge(runtime.message_id, runtime.channel_id, "ASSOCIATED_WITH", {"scope": "world"})
        for recipient_id in runtime.recipient_ids:
            self.graph.add_edge(runtime.message_id, recipient_id, "FORWARDED_TO", {"scope": "world"})
        if runtime.claim_id:
            self.graph.add_edge(runtime.message_id, runtime.claim_id, "CONTAINS_CLAIM", {"scope": "world"})
            self.graph.add_edge(runtime.message_id, runtime.claim_id, "ASSERTS", {"scope": "world"})
        if runtime.evidence_event_id:
            self.graph.add_edge(runtime.message_id, runtime.evidence_event_id, "REFERS_TO_EVENT", {"scope": "world"})
        if runtime.forwarded_from:
            self.graph.add_edge(runtime.message_id, runtime.forwarded_from, "FORWARDED_TO", {"scope": "world"})

    def to_dict(self) -> dict[str, Any]:
        return {"messages": {k: v.to_dict() for k, v in self.messages.items()}}

    @classmethod
    def from_dict(cls, payload: dict[str, Any], graph: PropertyGraph, overlay: BeliefOverlayManager) -> "CommunicationManager":
        manager = cls(graph=graph, overlay=overlay)
        manager.messages = {key: MessageRuntime.from_dict(value) for key, value in payload.get("messages", {}).items()}
        return manager
