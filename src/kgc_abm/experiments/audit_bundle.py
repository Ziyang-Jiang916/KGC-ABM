"""Audit bundle generator (task E).

Reads a finished run directory and produces a self-contained ``audit_bundle/``
folder. The bundle never crashes on missing inputs; instead it lists them in
``audit_summary.json`` and ``summary_key_metrics.md`` under ``missing``.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from kgc_abm.utils import dump_json, ensure_dir, load_json


LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(dict(row))
    except Exception as exc:
        LOGGER.warning("failed to read %s: %s", path, exc)
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception as exc:
        LOGGER.warning("failed to read %s: %s", path, exc)
    return out


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "None"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Bundle builder
# ---------------------------------------------------------------------------


def _file_status(path: Path, *, has_data: bool) -> str:
    """Return one of 'missing' | 'empty' | 'present'.

    Empty header-only CSVs and zero-length JSONL files are reported as
    ``empty`` so callers can distinguish them from genuinely absent files.
    """

    if not path.is_file():
        return "missing"
    try:
        size = path.stat().st_size
    except Exception:
        size = 0
    if size == 0:
        return "empty"
    return "present" if has_data else "empty"


def _per_branch_not_applicable(branch: str | None) -> set[str]:
    """Return the set of trace files that are *not_applicable* for the branch.

    * ``control`` branch       - no claim_response_trace expected.
    * ``A_route_disruption``   - claim_response_trace may be empty/NA.
    * ``B_caregiver_unavailable`` - claim_response_trace may be empty/NA.
    * ``C_public_claim_confirmation`` - all required.

    Anything not listed is treated as "expected and required".
    """

    branch = (branch or "").lower()
    if "control" in branch:
        return {"claim_response_trace"}
    if branch.startswith("a_") or "route_disruption" in branch:
        return {"claim_response_trace"}
    if branch.startswith("b_") or "caregiver_unavailable" in branch:
        return {"claim_response_trace"}
    return set()


def build_audit_bundle(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    include_prompts: bool = True,
    include_interviews: bool = True,
    include_decision_packets: bool = False,
    branch: str | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    out_dir = ensure_dir(out_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)

    # v5.1 repair: detailed trace_status replaces the binary "missing" list.
    # Each entry in trace_status is one of: present | missing | empty | not_applicable.
    trace_status: dict[str, str] = {}
    not_applicable = _per_branch_not_applicable(branch)
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "branch": branch or "",
        "trace_status": trace_status,
        "missing": [],          # backwards compatible: only truly missing files
        "empty": [],
        "not_applicable": sorted(not_applicable),
    }

    # Run metadata.
    run_summary = load_json(run_dir / "run_summary.json") or {}
    if not run_summary:
        trace_status["run_summary.json"] = _file_status(run_dir / "run_summary.json", has_data=False)
    else:
        trace_status["run_summary.json"] = "present"
    summary["run_summary"] = run_summary
    branch_manifest = load_json(run_dir / "branch_manifest.json") or {}
    summary["branch_manifest"] = branch_manifest
    if branch is None:
        # Backfill branch from manifest / run_summary if the caller didn't supply it.
        branch = branch_manifest.get("branch") or run_summary.get("branch_id") or ""
        not_applicable = _per_branch_not_applicable(branch)
        summary["branch"] = branch
        summary["not_applicable"] = sorted(not_applicable)

    # Traces.
    traces_dir = run_dir / "traces"
    decision_rows = _read_csv(traces_dir / "decision_trace.csv")
    task_rows = _read_csv(traces_dir / "task_trace.csv")
    task_timing_rows = _read_csv(traces_dir / "task_timing_trace.csv")
    coord_rows = _read_csv(traces_dir / "coordination_trace.csv")
    comm_rows = _read_csv(traces_dir / "communication_trace.csv")
    claim_rows = _read_csv(traces_dir / "claim_response_trace.csv")
    prompt_rows = _read_jsonl(traces_dir / "llm_prompt_records.jsonl") if include_prompts else []

    def _classify(name: str, rows: list[dict[str, Any]]) -> str:
        path = traces_dir / name
        key = name.replace(".csv", "").replace(".jsonl", "")
        if key in not_applicable:
            return "not_applicable"
        return _file_status(path, has_data=bool(rows))

    trace_status["traces/decision_trace.csv"] = _classify("decision_trace.csv", decision_rows)
    trace_status["traces/task_trace.csv"] = _classify("task_trace.csv", task_rows)
    trace_status["traces/task_timing_trace.csv"] = _classify("task_timing_trace.csv", task_timing_rows)
    trace_status["traces/coordination_trace.csv"] = _classify("coordination_trace.csv", coord_rows)
    trace_status["traces/communication_trace.csv"] = _classify("communication_trace.csv", comm_rows)
    trace_status["traces/claim_response_trace.csv"] = _classify("claim_response_trace.csv", claim_rows)
    if include_prompts:
        trace_status["traces/llm_prompt_records.jsonl"] = _classify(
            "llm_prompt_records.jsonl", prompt_rows
        )

    # Backwards-compatible "missing" / "empty" lists.
    for key, status in trace_status.items():
        if status == "missing":
            summary["missing"].append(key)
        elif status == "empty":
            summary["empty"].append(key)

    # Fallback / invalid / deadline rejection details.
    fallback_rows = [r for r in decision_rows if _truthy(r.get("fallback_used"))]
    invalid_rows = [r for r in decision_rows if "invalid" in str(r.get("validation_status", "")).lower()]
    deadline_rejects = [r for r in decision_rows if "deadline" in str(r.get("validation_status", "")).lower()]

    # Near-late tasks.
    near_late_rows: list[dict[str, Any]] = []
    for row in task_timing_rows:
        margin = _safe_float(row.get("deadline_margin_minutes"), 999.0)
        if -5.0 <= margin <= 5.0:
            near_late_rows.append(row)

    # Coordination / communication / claim summaries.
    private_dms = [r for r in comm_rows if str(r.get("message_type", "")).lower() == "directmessage"]

    # Interview audit.
    interview_dir = run_dir / "interview_audit"
    interview_records: list[dict[str, Any]] = []
    if include_interviews:
        interview_records = _read_jsonl(interview_dir / "interview_records.jsonl")
        if not interview_records:
            status = _file_status(interview_dir / "interview_records.jsonl", has_data=False)
            trace_status["interview_audit/interview_records.jsonl"] = status
            if status == "missing":
                summary["missing"].append("interview_audit/interview_records.jsonl")
            elif status == "empty":
                summary["empty"].append("interview_audit/interview_records.jsonl")
        else:
            trace_status["interview_audit/interview_records.jsonl"] = "present"

    # Build CSVs.
    _write_csv(out_dir / "fallback_details.csv", fallback_rows)
    _write_csv(out_dir / "invalid_decision_details.csv", invalid_rows)
    _write_csv(out_dir / "deadline_constraint_rejections.csv", deadline_rejects)
    _write_csv(out_dir / "near_late_details.csv", near_late_rows)
    _write_csv(out_dir / "coordination_events.csv", coord_rows)
    _write_csv(out_dir / "communication_events.csv", comm_rows)
    _write_csv(out_dir / "claim_response_summary.csv", claim_rows)

    # Sample of prompt logs.
    if include_prompts and prompt_rows:
        sample = prompt_rows[: min(100, len(prompt_rows))]
        with (out_dir / "llm_prompt_records_sample.jsonl").open("w", encoding="utf-8") as fh:
            for r in sample:
                fh.write(json.dumps(r, ensure_ascii=False))
                fh.write("\n")
    else:
        (out_dir / "llm_prompt_records_sample.jsonl").write_text("", encoding="utf-8")

    # Interview records copy.
    if interview_records:
        shutil.copyfile(interview_dir / "interview_records.jsonl", out_dir / "interview_records.jsonl")
        if (interview_dir / "evidence_cards.jsonl").is_file():
            shutil.copyfile(interview_dir / "evidence_cards.jsonl", out_dir / "evidence_cards.jsonl")
        else:
            (out_dir / "evidence_cards.jsonl").write_text("", encoding="utf-8")
    else:
        (out_dir / "interview_records.jsonl").write_text("", encoding="utf-8")
        (out_dir / "evidence_cards.jsonl").write_text("", encoding="utf-8")

    # Raw trace manifest reference.
    raw_manifest = load_json(run_dir / "raw_trace_manifest.json") or {}
    if not raw_manifest:
        trace_status["raw_trace_manifest.json"] = _file_status(run_dir / "raw_trace_manifest.json", has_data=False)
        if trace_status["raw_trace_manifest.json"] == "missing":
            summary["missing"].append("raw_trace_manifest.json")
        elif trace_status["raw_trace_manifest.json"] == "empty":
            summary["empty"].append("raw_trace_manifest.json")
    else:
        trace_status["raw_trace_manifest.json"] = "present"
    dump_json(out_dir / "raw_trace_manifest.json", raw_manifest)

    # Aggregate metrics for summary.
    metrics = {
        "total_decisions": len(decision_rows),
        "fallback_decisions": len(fallback_rows),
        "fallback_rate": round(len(fallback_rows) / max(1, len(decision_rows)), 4),
        "invalid_decisions": len(invalid_rows),
        "deadline_rejections": len(deadline_rejects),
        "near_late_tasks": len(near_late_rows),
        "task_trace_rows": len(task_rows),
        "task_timing_rows": len(task_timing_rows),
        "coordination_events": len(coord_rows),
        "communication_events": len(comm_rows),
        "private_direct_messages": len(private_dms),
        "claim_response_rows": len(claim_rows),
        "interview_records": len(interview_records),
        "interview_grounding_pass_rate": (
            round(sum(1 for r in interview_records if r.get("grounding_status") == "grounded") / len(interview_records), 4)
            if interview_records else 0.0
        ),
        "prompt_records": len(prompt_rows),
    }
    summary["metrics"] = metrics

    # Markdown summary.
    md_lines = [
        "# Audit Bundle - Key Metrics",
        "",
        f"- Run dir: `{run_dir}`",
        f"- Branch id: `{run_summary.get('branch_id') or branch_manifest.get('branch_id') or '(none)'}`",
        f"- Experiment mode: `{run_summary.get('experiment_mode') or '(unknown)'}`",
        f"- Total decisions: **{metrics['total_decisions']}**",
        f"- Fallback decisions: **{metrics['fallback_decisions']}** "
        f"({metrics['fallback_rate']*100:.2f}%)",
        f"- Invalid decisions: **{metrics['invalid_decisions']}**",
        f"- Deadline-constraint rejections: **{metrics['deadline_rejections']}**",
        f"- Near-late tasks (-5..+5 min): **{metrics['near_late_tasks']}**",
        f"- Coordination events: **{metrics['coordination_events']}**",
        f"- Private DirectMessages: **{metrics['private_direct_messages']}**",
        f"- Claim response rows: **{metrics['claim_response_rows']}**",
        f"- Prompt records: **{metrics['prompt_records']}**",
        f"- Interview records: **{metrics['interview_records']}** "
        f"(grounded pass rate {metrics['interview_grounding_pass_rate']*100:.2f}%)",
        "",
        "## Source file status (missing / empty / not_applicable / present)",
    ]
    grouped: dict[str, list[str]] = {"missing": [], "empty": [], "not_applicable": [], "present": []}
    for k, v in sorted(trace_status.items()):
        grouped.setdefault(v, []).append(k)
    for status_key in ("missing", "empty", "not_applicable", "present"):
        items = grouped.get(status_key, [])
        md_lines.append(f"### {status_key} ({len(items)})")
        if not items:
            md_lines.append("- (none)")
        else:
            for it in items:
                md_lines.append(f"- {it}")
    (out_dir / "summary_key_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Interview summary markdown.
    if interview_records:
        lines = ["# Interview audit summary", ""]
        for rec in interview_records:
            lines.append(
                f"- {rec.get('agent_id')} | type={rec.get('question_type')} | "
                f"grounding={rec.get('grounding_status')} | flags={rec.get('quality_flags')}"
            )
        (out_dir / "interview_audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        (out_dir / "interview_audit_summary.md").write_text(
            "# Interview audit summary\n\n(missing or empty)\n", encoding="utf-8"
        )

    # Prompt logging summary markdown.
    if include_prompts and prompt_rows:
        lines = [
            "# Prompt logging summary",
            "",
            f"- total records: {len(prompt_rows)}",
        ]
        # Tally by call type.
        by_type: dict[str, int] = {}
        for r in prompt_rows:
            ct = str(r.get("llm_call_type") or "unknown")
            by_type[ct] = by_type.get(ct, 0) + 1
        for k, v in sorted(by_type.items()):
            lines.append(f"- {k}: {v}")
        (out_dir / "prompt_logging_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        (out_dir / "prompt_logging_summary.md").write_text(
            "# Prompt logging summary\n\n(missing or empty - run with prompt logging enabled)\n",
            encoding="utf-8",
        )

    # Decision packet examples. Stage 3 expects the file to exist even when the
    # caller did not ask for reconstructed packets; in that case we write a
    # short placeholder rather than silently omitting the artifact.
    examples_path = out_dir / "reconstructed_decision_packet_examples.md"
    lines = ["# Reconstructed decision packet examples", ""]
    if include_decision_packets and decision_rows:
        for row in decision_rows[:5]:
            lines.append(f"## decision_id={row.get('decision_id')}")
            lines.append(f"- agent_id: {row.get('agent_id')}")
            lines.append(f"- selected_action: {row.get('selected_action')}")
            lines.append(f"- accepted: {row.get('accepted')}")
            lines.append(f"- explanation: {row.get('explanation') or row.get('rationale')}")
            lines.append("")
    elif not decision_rows:
        lines.append("No decision_trace rows were available for reconstruction.")
    else:
        lines.append("Decision-packet reconstruction was not requested; rerun with --include-decision-packets for examples.")
    examples_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary["audit_summary_path"] = str(out_dir / "audit_summary.json")
    dump_json(out_dir / "audit_summary.json", summary)
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in row.items()})
