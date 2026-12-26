from __future__ import annotations

from kgc_abm.developer.interview import AgentInterviewer


def test_interview_evidence_cards_are_deduplicated_by_claim_event_route() -> None:
    interviewer = AgentInterviewer()
    cards = [
        interviewer._card("card_claim_a", "Known claim: route disrupted", ["claim_1"], dedupe_key="claim:claim_1"),
        interviewer._card("card_claim_b", "Known claim: route disrupted", ["claim_1"], dedupe_key="claim:claim_1"),
        interviewer._card("card_event_a", "Related event", ["evt_1"], dedupe_key="event:evt_1"),
    ]
    deduped = interviewer._dedupe_cards(cards)
    assert [card["card_id"] for card in deduped] == ["card_claim_a", "card_event_a"]

    answer, cited = interviewer._answer_from_cards("key_messages", deduped)
    assert cited == ["card_claim_a"]
    assert answer.count("Known claim: route disrupted") == 1
