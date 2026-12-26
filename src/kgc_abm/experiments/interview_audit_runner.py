"""Batch interview audit runner.

Used by the ``interview-audit`` CLI to produce ``interview_records.jsonl`` /
``.csv``, ``evidence_cards.jsonl`` and a ``failed_or_weak_answers.md`` summary.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.developer.interview_audit import InterviewAuditor
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import dump_json, ensure_dir, load_json


LOGGER = logging.getLogger(__name__)


DEFAULT_QUESTIONS: list[dict[str, str]] = [
    {"agent_id": "agent_diego", "question": "你今天接下来要做什么？"},
    {"agent_id": "agent_mei", "question": "你今天和接送 Ava 有关的任务是什么？"},
    {"agent_id": "agent_riya", "question": "你今天在学校或家庭中分别有什么责任？"},
    {"agent_id": "agent_jun", "question": "你今天是否可能作为 Ava pickup 的 backup，为什么？"},
    {"agent_id": "agent_grace", "question": "你今天是否可能作为某项 pickup 的 backup？"},
    {"agent_id": "agent_nora", "question": "你今天和孩子接送有关的任务是什么？"},
]


def run_interview_audit(
    simulation: KGCSimulation,
    questions: Iterable[dict[str, Any]],
    out_dir: str | Path,
    *,
    memory_mode: str = "graph",
) -> dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    auditor = InterviewAuditor(memory_mode=memory_mode)
    records_path = out_dir / "interview_records.jsonl"
    csv_path = out_dir / "interview_records.csv"
    cards_path = out_dir / "evidence_cards.jsonl"
    weak_path = out_dir / "failed_or_weak_answers.md"

    records: list[dict[str, Any]] = []
    cards_written = 0
    weak_lines: list[str] = ["# Failed or weak interview answers", ""]
    grounded = 0
    total = 0

    with records_path.open("w", encoding="utf-8") as recs_fh, cards_path.open("w", encoding="utf-8") as cards_fh:
        for q in questions:
            agent_id = str(q.get("agent_id", "")).strip()
            question = str(q.get("question", "")).strip()
            if not agent_id or not question:
                continue
            try:
                rec = auditor.audit(simulation, agent_id, question)
            except Exception as exc:
                LOGGER.warning("interview audit failed for %s: %s", agent_id, exc)
                weak_lines.append(f"- audit error for {agent_id}: {exc}")
                continue
            records.append(rec.to_dict())
            recs_fh.write(json.dumps(rec.to_dict(), ensure_ascii=False))
            recs_fh.write("\n")
            for card in rec.evidence_cards:
                cards_fh.write(json.dumps(card, ensure_ascii=False))
                cards_fh.write("\n")
                cards_written += 1
            total += 1
            if rec.grounding_status in {"grounded"}:
                grounded += 1
            if rec.grounding_status in {"unsupported", "partially_grounded"} or rec.quality_flags:
                weak_lines.append(
                    f"- **{rec.agent_id}** ({rec.question_type}) -> {rec.grounding_status}: "
                    f"{rec.question} -- flags={rec.quality_flags}, missing={rec.missing_expected_evidence}"
                )

    if records:
        fieldnames = sorted({key for r in records for key in r.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in records:
                writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in row.items()})
    else:
        csv_path.write_text("", encoding="utf-8")

    summary = {
        "total_interviews": total,
        "grounded": grounded,
        "weak_or_unsupported": total - grounded,
        "grounding_pass_rate": round(grounded / total, 4) if total else 0.0,
        "evidence_cards_written": cards_written,
        "memory_mode": memory_mode,
    }
    dump_json(out_dir / "interview_summary.json", summary)
    weak_path.write_text("\n".join(weak_lines) + "\n", encoding="utf-8")
    return summary


def run_default_interview_audit(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    memory_mode: str = "graph",
) -> dict[str, Any]:
    payload = load_json(checkpoint_path)
    if payload is None:
        raise FileNotFoundError(checkpoint_path)
    sim = KGCSimulation.from_dict(payload)
    return run_interview_audit(sim, DEFAULT_QUESTIONS, out_dir, memory_mode=memory_mode)


def run_interview_audit_from_questions_file(
    checkpoint_path: str | Path,
    questions_file: str | Path,
    out_dir: str | Path,
    *,
    memory_mode: str = "graph",
) -> dict[str, Any]:
    payload = load_json(checkpoint_path)
    if payload is None:
        raise FileNotFoundError(checkpoint_path)
    sim = KGCSimulation.from_dict(payload)
    qf = load_json(questions_file)
    if qf is None:
        raise FileNotFoundError(questions_file)
    if isinstance(qf, dict) and "questions" in qf:
        qs = qf["questions"]
    elif isinstance(qf, list):
        qs = qf
    else:
        qs = []
    # Support both list-of-{agent_id,question} and list-of-{agent_id,questions:[]}.
    flat: list[dict[str, Any]] = []
    for entry in qs:
        if isinstance(entry, dict) and "questions" in entry:
            for q in entry["questions"]:
                flat.append({
                    "agent_id": entry.get("agent_id"),
                    "question": q.get("text") if isinstance(q, dict) else str(q),
                    "type": q.get("type") if isinstance(q, dict) else "",
                })
        else:
            flat.append(entry)
    return run_interview_audit(sim, flat, out_dir, memory_mode=memory_mode)
