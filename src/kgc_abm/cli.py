from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path
from typing import Any

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.interview import AgentInterviewer
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.developer.checkpoint import CheckpointManager
from kgc_abm.utils import configure_basic_logging, dump_json, ensure_dir, load_json, parse_dt


LOGGER = logging.getLogger(__name__)

PUBLIC_DAY8_BRANCHES = [
    "A_route_disruption",
    "B_caregiver_unavailable",
    "C_public_claim_confirmation",
]


try:  # pragma: no cover - optional dependency
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KGC-ABM command line interface")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a KGC-ABM scenario")
    run.add_argument("--config", required=True)
    run.add_argument("--out", "--output", dest="out", default=None)
    run.add_argument("--experiment-mode", default=None, help="Experiment mode preset, e.g. full_kgc_abm or llm_enabled")
    # v5.2.2: explicit scenario override + opt-in audit/logging flags so
    # the formal three-day baseline command can be expressed as a single
    # CLI invocation as documented in the v5.2.2 prompt section 6.2.
    run.add_argument(
        "--scenario",
        default=None,
        help="Optional override for the scenario YAML referenced by the config.",
    )
    run.add_argument(
        "--enable-prompt-logging",
        "--prompt-logging",
        dest="enable_prompt_logging",
        action="store_true",
        help="Force-enable prompt logging (overrides the config's logging.* flags).",
    )
    run.add_argument(
        "--enable-interview-audit",
        "--interview-audit",
        dest="enable_interview_audit",
        action="store_true",
        help="After the run completes, run the rule-grounded interview auditor on the final checkpoint.",
    )
    run.add_argument(
        "--enable-audit-bundle",
        "--audit-bundle",
        dest="enable_audit_bundle",
        action="store_true",
        help="After the run completes, build an audit_bundle/ directory inside the output dir.",
    )

    sim = sub.add_parser("simulate", help="Backward-compatible alias for run")
    sim.add_argument("--config", required=True)
    sim.add_argument("--output", "--out", dest="output", default=None)
    sim.add_argument("--experiment-mode", default=None)

    compare = sub.add_parser("compare", help="Compare run_summary.json files across runs")
    compare.add_argument("--runs", nargs="+", required=True, help="Run directories or run_summary.json paths")
    compare.add_argument("--out", required=True, help="Directory for comparison_summary.json and comparison_metrics.csv")

    resume = sub.add_parser("resume-run", help="Resume a saved checkpoint for a bounded number of steps, until a time, or additional days")
    resume.add_argument("--checkpoint", required=True)
    resume.add_argument("--config", default=None, help="Optional config override for future ticks/exports")
    resume.add_argument("--out", default=None)
    resume.add_argument("--steps", type=int, default=0)
    resume.add_argument("--until-time", default=None, help="Absolute ISO timestamp or same-day HH:MM")
    resume.add_argument("--days", type=int, default=0, help="Additional full simulation days to run")

    interview = sub.add_parser("interview", help="Interview an agent from a checkpoint")
    interview.add_argument("--checkpoint", required=True)
    interview.add_argument("--agent", required=True)
    interview.add_argument("--question", default=None)
    interview.add_argument("--llm", action="store_true", help="Use graph-state RAG answer generation in addition to the rule audit")
    interview.add_argument(
        "--memory-mode",
        choices=["graph"],
        default="graph",
        help="Use KGC evidence cards for graph-grounded interview answers.",
    )
    interview.add_argument("--save", "--out", dest="save", default=None)

    export = sub.add_parser("export-neo4j", help="Export Neo4j-compatible files from a checkpoint")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--out", required=True)

    rewind = sub.add_parser("rewind", help="Load a checkpoint and continue the simulation for more steps")
    rewind.add_argument("--checkpoint", required=True)
    rewind.add_argument("--steps", type=int, default=6)
    rewind.add_argument("--out", default=None)

    inject = sub.add_parser("inject-event", help="Inject a developer route event into a checkpoint and optionally continue")
    inject.add_argument("--checkpoint", required=True)
    inject.add_argument("--event-json", default=None, help="JSON file with event_id/name/route_id/... fields")
    inject.add_argument("--out", default=None)
    inject.add_argument("--event-id", default=None)
    inject.add_argument("--name", default=None)
    inject.add_argument("--route-id", default=None)
    inject.add_argument("--severity", default="high")
    inject.add_argument("--start-at", default=None)
    inject.add_argument("--end-at", default=None)
    inject.add_argument("--reliability", type=float, default=0.3)
    inject.add_argument("--travel-time-multiplier", type=float, default=2.0)
    inject.add_argument("--description", default="Developer injected route disruption")
    inject.add_argument("--steps", type=int, default=0)
    inject.add_argument("--continue-until", default=None, help="Absolute ISO timestamp or same-day HH:MM for branch continuation")
    inject.add_argument("--event-time", default=None, help="Alias for start_at when using event JSON templates")

    validate = sub.add_parser("validate-event", help="Validate an event injection JSON against a checkpoint's route/task graph")
    validate.add_argument("--checkpoint", required=True)
    validate.add_argument("--event-json", required=True)
    validate.add_argument("--out", default=None, help="Optional JSON file or directory for validation output")

    post = sub.add_parser("post-public", help="Post a public message into a checkpoint")
    post.add_argument("--checkpoint", required=True)
    post.add_argument("--sender", required=True)
    post.add_argument("--channel", required=True)
    post.add_argument("--text", required=True)
    post.add_argument("--claim-id", default=None)

    dm = sub.add_parser("send-dm", help="Send a developer direct message into a checkpoint")
    dm.add_argument("--checkpoint", required=True)
    dm.add_argument("--sender", required=True)
    dm.add_argument("--recipient", required=True)
    dm.add_argument("--text", required=True)
    dm.add_argument("--claim-id", default=None)

    unavail = sub.add_parser("set-unavailable", help="Mark an agent unavailable in a checkpoint")
    unavail.add_argument("--checkpoint", required=True)
    unavail.add_argument("--agent", required=True)
    unavail.add_argument("--until", required=True)
    unavail.add_argument("--note", required=True)

    route = sub.add_parser("set-route", help="Modify a route state in a checkpoint")
    route.add_argument("--checkpoint", required=True)
    route.add_argument("--route-id", required=True)
    route.add_argument("--availability", choices=["true", "false"], default=None)
    route.add_argument("--reliability", type=float, default=None)
    route.add_argument("--travel-time-multiplier", type=float, default=None)

    facility = sub.add_parser("set-facility", help="Modify a facility state in a checkpoint")
    facility.add_argument("--checkpoint", required=True)
    facility.add_argument("--facility-id", required=True)
    facility.add_argument("--availability", choices=["true", "false"], default=None)
    facility.add_argument("--contention", type=float, default=None)

    # ---- v5 subcommands -------------------------------------------------

    iaud = sub.add_parser(
        "interview-audit",
        help="Run the rule-grounded interview auditor over a checkpoint and emit interview_records.jsonl",
    )
    iaud.add_argument("--checkpoint", required=True, help="Path to a checkpoint JSON")
    iaud.add_argument("--questions", default=None, help="Optional questions JSON file")
    iaud.add_argument("--out", required=True, help="Output directory")
    iaud.add_argument(
        "--memory-mode",
        choices=["graph"],
        default="graph",
        help="Use KGC evidence cards for graph-grounded audit answers.",
    )

    abundle = sub.add_parser(
        "audit-bundle",
        help="Build a self-contained audit bundle from a finished run directory",
    )
    abundle.add_argument("--run-dir", "--run", dest="run_dir", required=True)
    abundle.add_argument("--out", required=True)
    abundle.add_argument("--no-prompts", action="store_true")
    abundle.add_argument("--include-prompts", dest="no_prompts", action="store_false", help="Alias-compatible explicit include flag; prompts are included by default.")
    abundle.add_argument("--no-interviews", action="store_true")
    abundle.add_argument("--include-interviews", dest="no_interviews", action="store_false", help="Alias-compatible explicit include flag; interviews are included by default.")
    abundle.add_argument("--include-decision-packets", action="store_true")
    abundle.add_argument(
        "--branch",
        default=None,
        help=(
            "Optional branch name (control, A_route_disruption, "
            "B_caregiver_unavailable, C_public_claim_confirmation). "
            "When provided, traces that are not_applicable for the branch "
            "are reported as such instead of missing."
        ),
    )

    day8 = sub.add_parser(
        "run-day8-branches",
        help="Run paper reproduction Day8 branches A/B/C from a Day7 baseline checkpoint",
    )
    day8.add_argument("--base-checkpoint", required=True)
    day8.add_argument("--config", required=True)
    day8.add_argument("--out", required=True)
    day8.add_argument(
        "--branches",
        nargs="+",
        default=list(PUBLIC_DAY8_BRANCHES),
        choices=PUBLIC_DAY8_BRANCHES,
        help="Subset of: A_route_disruption B_caregiver_unavailable C_public_claim_confirmation",
    )
    day8.add_argument("--enable-prompt-logging", "--prompt-logging", dest="enable_prompt_logging", action="store_true")
    day8.add_argument("--enable-interview-audit", "--interview-audit", dest="enable_interview_audit", action="store_true")
    day8.add_argument("--enable-audit-bundle", "--audit-bundle", dest="enable_audit_bundle", action="store_true")
    day8.add_argument(
        "--branch-day-label",
        default="DAY8",
        help="Logical branch-day label written to manifests. Defaults to DAY8.",
    )
    day8.add_argument(
        "--branch-output-prefix",
        default="day8",
        help="Output directory prefix for branch directories. Defaults to day8.",
    )
    day8.add_argument(
        "--skip-branchc-evidence-pack",
        action="store_true",
        help="Skip the automatic final_evidence_pack/ build for Branch C.",
    )
    day8.add_argument(
        "--selection-mode",
        choices=["fixed", "seeded-random"],
        default="fixed",
        help="Branch object selection mode. Defaults to fixed paper reproduction payloads.",
    )
    day8.add_argument(
        "--selection-seed",
        type=int,
        default=None,
        help="Seed used when --selection-mode seeded-random is selected.",
    )
    day8.add_argument(
        "--branch-payloads",
        default=None,
        help="Optional JSON payload mapping to pass to run-day8-branches in fixed mode.",
    )

    branchc_pack = sub.add_parser(
        "build-branchc-social-trust-evidence-pack",
        help="Build the formal Branch C social-trust final evidence pack from a completed Branch C run",
    )
    branchc_pack.add_argument("--run", required=True, help="Formal Branch C run directory")
    branchc_pack.add_argument("--out", required=True, help="Output directory for the formal Branch C social-trust evidence pack")

    breport = sub.add_parser(
        "baseline-report",
        help="Build the 3-day baseline figures + tables from a finished run",
    )
    breport.add_argument("--run-dir", "--run", dest="run_dir", required=True)
    breport.add_argument("--out", required=True)
    breport.add_argument("--bin-minutes", type=int, default=30)
    # v5.2: data-first stable output. ``--csv-only`` skips matplotlib
    # entirely (so font cache rebuilds, missing fonts, headless display
    # issues, etc. cannot stall the report). ``--no-figures`` is an
    # alias kept around because both names appear in the v5.2 spec.
    breport.add_argument(
        "--csv-only",
        action="store_true",
        help="Only write CSV / Markdown / JSON; skip all figures (matplotlib not imported).",
    )
    breport.add_argument(
        "--no-figures",
        action="store_true",
        help="Alias of --csv-only: write data tables only, do not render PNG/SVG figures.",
    )
    breport.add_argument(
        "--include-graph-viz",
        action="store_true",
        help="Also generate Python-native full and label-aggregated KGC graph figures/tables in the report directory.",
    )
    breport.add_argument(
        "--expected-days",
        type=int,
        default=None,
        help="Expected baseline horizon in days; if omitted, infer from run_summary/checkpoints and fall back to 3.",
    )
    breport.add_argument(
        "--beneficiary-adjusted-occupancy",
        action="store_true",
        help="Reconstruct child beneficiary locations for occupancy figures when old traces left children at home after dropoff.",
    )

    greport = sub.add_parser(
        "graph-report",
        help="Build Python-native KGC graph visualizations from run checkpoints without Neo4j",
    )
    greport.add_argument("--run-dir", "--run", dest="run_dir", required=True)
    greport.add_argument("--out", required=True)
    greport.add_argument("--checkpoints", default="day1,day2,day3", help="Comma-separated checkpoint tokens: day1,day2,day3,final or paths")
    greport.add_argument("--modes", default="full,aggregate", help="Comma-separated modes: full,aggregate,event_subgraph")
    greport.add_argument("--mode", default=None, help="Single mode alias, e.g. event_subgraph")
    greport.add_argument("--event-id", default=None, help="Event id for event_subgraph skeleton mode")
    greport.add_argument("--layout-seed", type=int, default=42)
    greport.add_argument("--expected-days", type=int, default=None, help="Optional shorthand to render day1..dayN checkpoints when --checkpoints is omitted or default.")
    greport.add_argument("--csv-only", action="store_true", help="Write CSV/JSON manifest only; skip PNG/SVG rendering")
    greport.add_argument("--no-figures", action="store_true", help="Alias for --csv-only")

    validate_visibility = sub.add_parser(
        "validate-visibility",
        help="Validate prompt text plus strict graph-semantic prompt-visible objects",
    )
    validate_visibility.add_argument("--run", required=True, help="Run or branch output directory")
    validate_visibility.add_argument("--out", required=True, help="Output directory for visibility validation artifacts")
    validate_visibility.add_argument("--strict-graph-semantic", action="store_true", help="Validate every prompt-visible node/edge against graph metadata and owner/visibility semantics")
    validate_visibility.add_argument("--require-metadata-complete", action="store_true", help="Require explicit visibility_scope/visibility_reason/owner or participant metadata on prompt-visible objects")

    validate_visibility_metadata = sub.add_parser(
        "validate-visibility-metadata",
        help="Metadata-complete visibility validation shorthand",
    )
    validate_visibility_metadata.add_argument("--run", required=True, help="Run or branch output directory")
    validate_visibility_metadata.add_argument("--out", required=True, help="Output directory for visibility metadata validation artifacts")

    migrate_visibility = sub.add_parser(
        "migrate-visibility-metadata",
        help="Conservatively migrate legacy checkpoint graph objects to explicit visibility metadata",
    )
    migrate_visibility.add_argument("--checkpoint", required=True, help="Checkpoint JSON to migrate")
    migrate_visibility.add_argument("--out", required=True, help="Path for migrated checkpoint JSON")
    migrate_visibility.add_argument("--report", required=True, help="Directory for migration report artifacts")

    return parser


def _load_checkpoint(path: str) -> KGCSimulation:
    payload = load_json(path)
    if payload is None:
        raise FileNotFoundError(path)
    return KGCSimulation.from_dict(payload)


def _load_env_if_possible() -> None:
    if load_dotenv is not None:
        load_dotenv()
        return
    env_path = Path(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


def _run_from_args(
    config_path: str,
    out: str | None,
    experiment_mode: str | None,
    *,
    scenario: str | None = None,
    enable_prompt_logging: bool = False,
    enable_interview_audit: bool = False,
    enable_audit_bundle: bool = False,
) -> dict[str, Any]:
    config = RuntimeConfig.from_yaml(config_path)
    if experiment_mode:
        config = config.with_experiment_mode(experiment_mode)
    if scenario:
        # Override the scenario path declared by the config so that the
        # v5.2.2 formal command shape works without editing YAML.
        config.scenario_path = str(scenario)
    if enable_prompt_logging:
        # Toggle the logging block in the live config so any later
        # config_snapshot.yaml records the actual setting used.
        try:
            log_cfg = config.logging
            for attr, value in (
                ("prompt_logging_enabled", True),
                ("prompt_log_full_prompt", True),
                ("prompt_log_raw_response", True),
                ("prompt_log_include_decision_packet", True),
                ("prompt_log_include_evidence", True),
                ("prompt_log_redact_secrets", True),
            ):
                if hasattr(log_cfg, attr):
                    setattr(log_cfg, attr, value)
        except Exception:
            LOGGER.warning("could not enable prompt logging on RuntimeConfig", exc_info=True)
    output_dir = Path(out) if out else Path("outputs") / config.simulation.run_name
    log_file = ensure_dir(output_dir / "logs") / "simulate.log"
    configure_basic_logging(config.simulation.log_level, log_file=log_file)
    sim = KGCSimulation(config=config, output_dir=output_dir)
    summary = sim.run()
    # Optional post-run hooks: build interview_audit/ and audit_bundle/.
    if enable_interview_audit:
        try:
            from kgc_abm.experiments.interview_audit_runner import (
                run_default_interview_audit,
            )
            cp_dir = output_dir / "checkpoints"
            candidates = sorted(cp_dir.glob("checkpoint_day_*_end.json"))
            cp = candidates[-1] if candidates else (cp_dir / "checkpoint_final.json")
            if cp.is_file():
                run_default_interview_audit(cp, output_dir / "interview_audit")
        except Exception:
            LOGGER.warning("post-run interview_audit failed", exc_info=True)
    if enable_audit_bundle:
        try:
            from kgc_abm.experiments.audit_bundle import build_audit_bundle
            build_audit_bundle(output_dir, output_dir / "audit_bundle")
        except Exception:
            LOGGER.warning("post-run audit_bundle failed", exc_info=True)
    return summary


def _summary_path(run: str) -> Path:
    p = Path(run)
    return p if p.name == "run_summary.json" else p / "run_summary.json"


def _compare_runs(runs: list[str], out: str) -> dict[str, Any]:
    out_dir = ensure_dir(out)
    rows: list[dict[str, Any]] = []
    for run in runs:
        path = _summary_path(run)
        payload = load_json(path)
        if payload is None:
            raise FileNotFoundError(path)
        mode = payload.get("experiment_mode", {})
        rows.append(
            {
                "run": str(path.parent),
                "scenario": payload.get("scenario"),
                "experiment_mode": mode.get("name") if isinstance(mode, dict) else str(mode),
                "days": payload.get("days"),
                "rounds": payload.get("rounds"),
                "resolved_task_success_rate": payload.get("resolved_task_success_rate", payload.get("task_success_rate")),
                "all_task_completion_rate": payload.get("all_task_completion_rate"),
                "task_success_rate": payload.get("task_success_rate"),
                "deadline_missed_count": payload.get("deadline_missed_count", payload.get("lateness_missed_deadline")),
                "fallback_rate": payload.get("fallback_rate"),
                "subgraph_budget_hit_rate": payload.get("subgraph_budget_hit_rate"),
                "coordination_success_rate": payload.get("coordination_success_rate"),
                "claim_correction_adoption_rate": payload.get("claim_correction_adoption_rate"),
                "stale_belief_count": payload.get("stale_belief_count"),
                "decision_count": payload.get("decision_count"),
                "reflection_count": payload.get("reflection_count"),
                "graph_node_count": payload.get("graph_stats", {}).get("node_count"),
                "graph_edge_count": payload.get("graph_stats", {}).get("edge_count"),
            }
        )
    metrics_path = out_dir / "comparison_metrics.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    result = {"runs": rows, "metrics_csv": str(metrics_path)}
    dump_json(out_dir / "comparison_summary.json", result)
    return result


def _reset_output_dir(sim: KGCSimulation, out: str | None) -> None:
    if not out:
        return
    sim.output_dir = ensure_dir(out)
    sim.logs_dir = ensure_dir(sim.output_dir / "logs")
    sim.exports_dir = ensure_dir(sim.output_dir / "exports")
    sim.trace_dir = ensure_dir(sim.output_dir / "traces")
    sim.checkpoints = CheckpointManager(sim.output_dir)


def _parse_resume_until(sim: KGCSimulation, value: str | None):
    if not value:
        return None
    if "T" in value:
        return parse_dt(value)
    hour, minute = [int(part) for part in value.split(":")[:2]]
    current = sim.world.current_dt
    return current.replace(hour=hour, minute=minute, second=0, microsecond=0)


def _continue_simulation(sim: KGCSimulation, steps: int = 0, until_time: str | None = None, days: int = 0) -> dict[str, Any]:
    start_round = sim.world.current_round
    start_day = sim.world.current_day_index
    until_dt = _parse_resume_until(sim, until_time)
    if days and days > 0:
        sim.config.simulation.days = max(sim.config.simulation.days, sim.world.current_day_index + days - 1)
        summary = sim.run()
        summary["resume_start_round"] = start_round
        summary["resume_start_day"] = start_day
        return summary
    if until_dt is not None:
        while sim.world.current_dt < until_dt:
            sim._start_day_if_needed(sim.world.current_day_index)
            sim.step()
    else:
        for _ in range(max(0, steps)):
            sim._start_day_if_needed(sim.world.current_day_index)
            sim.step()
    sim.write_outputs()
    summary = sim._build_summary()
    dump_json(sim.output_dir / "run_summary.json", summary)
    sim._write_audit_report(summary)
    sim._write_run_readme(summary)
    summary["resume_start_round"] = start_round
    summary["resume_start_day"] = start_day
    return summary


def _inject_args(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if args.event_json:
        loaded = load_json(args.event_json)
        if loaded is None:
            raise FileNotFoundError(args.event_json)
        payload.update(loaded)
    payload.update({k: v for k, v in {
        "event_id": args.event_id,
        "name": args.name,
        "route_id": args.route_id,
        "severity": args.severity,
        "start_at": args.start_at or args.event_time,
        "event_time": args.event_time,
        "end_at": args.end_at,
        "reliability": args.reliability,
        "travel_time_multiplier": args.travel_time_multiplier,
        "description": args.description,
    }.items() if v is not None})
    if payload.get("events"):
        missing = [key for key in ["event_id", "name"] if not payload.get(key)]
    else:
        missing = [key for key in ["event_id", "name", "route_id", "start_at"] if not payload.get(key)]
    if missing:
        raise ValueError(f"inject-event missing required field(s): {', '.join(missing)}")
    return payload


def _branchc_evidence_pack_targets(manifest: dict[str, Any]) -> list[tuple[Path, Path]]:
    targets: list[tuple[Path, Path]] = []
    for branch in manifest.get("branches", []) or []:
        if not isinstance(branch, dict):
            continue
        if branch.get("branch") != "C_public_claim_confirmation":
            continue
        branch_dir_raw = branch.get("branch_dir")
        if not branch_dir_raw:
            continue
        branch_dir = Path(str(branch_dir_raw))
        targets.append((branch_dir, branch_dir / "final_evidence_pack"))
    return targets


def _load_branch_payloads(path: str | Path) -> dict[str, dict[str, Any]]:
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Branch payload JSON is not an object: {path}")
    if isinstance(payload.get("payloads"), dict):
        payload = payload["payloads"]
    return {
        str(branch): dict(branch_payload)
        for branch, branch_payload in payload.items()
        if isinstance(branch_payload, dict)
    }


def _scenario_path_from_config(config_path: str | Path) -> Path:
    config_file = Path(config_path)
    config = RuntimeConfig.from_yaml(config_file)
    scenario_path = Path(config.scenario_path)
    if scenario_path.is_absolute():
        return scenario_path
    candidates = [
        Path.cwd() / scenario_path,
        config_file.parent / scenario_path,
        config_file.parent.parent / scenario_path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path.cwd() / scenario_path


def _build_branchc_evidence_packs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    from kgc_abm.experiments.branchc2_public_official import (
        build_branchc_formal_social_trust_evidence_pack,
    )

    built: list[dict[str, Any]] = []
    for run_dir, out_dir in _branchc_evidence_pack_targets(manifest):
        evidence_manifest = build_branchc_formal_social_trust_evidence_pack(run_dir, out_dir)
        built.append(
            {
                "run_dir": str(run_dir),
                "out_dir": str(out_dir),
                "manifest_version": evidence_manifest.get("manifest_version"),
                "rc_version": evidence_manifest.get("rc_version"),
                "blocking_issues": evidence_manifest.get("blocking_issues", []),
            }
        )
    return built


def main() -> None:
    _load_env_if_possible()
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        summary = _run_from_args(
            args.config,
            args.out,
            args.experiment_mode,
            scenario=getattr(args, "scenario", None),
            enable_prompt_logging=bool(getattr(args, "enable_prompt_logging", False)),
            enable_interview_audit=bool(getattr(args, "enable_interview_audit", False)),
            enable_audit_bundle=bool(getattr(args, "enable_audit_bundle", False)),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "simulate":
        summary = _run_from_args(args.config, args.output, args.experiment_mode)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "compare":
        result = _compare_runs(args.runs, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    # ---- v5 subcommand dispatch ----------------------------------------
    if args.command == "interview-audit":
        from kgc_abm.experiments.interview_audit_runner import (
            run_default_interview_audit,
            run_interview_audit_from_questions_file,
        )

        configure_basic_logging("INFO")
        if args.questions:
            summary = run_interview_audit_from_questions_file(
                args.checkpoint, args.questions, args.out, memory_mode=args.memory_mode
            )
        else:
            summary = run_default_interview_audit(args.checkpoint, args.out, memory_mode=args.memory_mode)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "audit-bundle":
        from kgc_abm.experiments.audit_bundle import build_audit_bundle

        configure_basic_logging("INFO")
        result = build_audit_bundle(
            args.run_dir,
            args.out,
            include_prompts=not args.no_prompts,
            include_interviews=not args.no_interviews,
            include_decision_packets=args.include_decision_packets,
            branch=args.branch,
        )
        print(json.dumps({
            "trace_status": result.get("trace_status", {}),
            "missing": result.get("missing", []),
            "empty": result.get("empty", []),
            "not_applicable": result.get("not_applicable", []),
            "metrics": result.get("metrics", {}),
        }, ensure_ascii=False, indent=2))
        return

    if args.command == "run-day8-branches":
        from kgc_abm.experiments.day4_branches import run_day4_branches

        configure_basic_logging("INFO")
        branch_payloads = None
        selection_manifest_path = None
        if args.branch_payloads and args.selection_mode == "seeded-random":
            raise SystemExit("--branch-payloads cannot be combined with --selection-mode seeded-random")
        if args.branch_payloads:
            branch_payloads = _load_branch_payloads(args.branch_payloads)
        if args.selection_mode == "seeded-random":
            if args.selection_seed is None:
                raise SystemExit("--selection-seed is required when --selection-mode seeded-random is used")
            from kgc_abm.experiments.branch_sampling import (
                generate_branch_selection,
                write_branch_selection_manifest,
            )

            selection_manifest = generate_branch_selection(
                scenario_path=_scenario_path_from_config(args.config),
                branches=args.branches,
                seed=int(args.selection_seed),
                branch_day_label=getattr(args, "branch_day_label", "DAY8"),
            )
            selection_manifest_path = write_branch_selection_manifest(selection_manifest, args.out)
            branch_payloads = selection_manifest["payloads"]
        manifest = run_day4_branches(
            base_checkpoint=args.base_checkpoint,
            out_dir=args.out,
            branches=args.branches,
            config_path=args.config,
            branch_payloads=branch_payloads,
            enable_prompt_logging=bool(getattr(args, "enable_prompt_logging", False)),
            enable_interview_audit=bool(getattr(args, "enable_interview_audit", False)),
            enable_audit_bundle=bool(getattr(args, "enable_audit_bundle", False)),
            branch_day_label=getattr(args, "branch_day_label", "DAY8"),
            branch_output_prefix=getattr(args, "branch_output_prefix", "day8"),
        )
        evidence_packs: list[dict[str, Any]] = []
        if not bool(getattr(args, "skip_branchc_evidence_pack", False)):
            evidence_packs = _build_branchc_evidence_packs(manifest)
        print(
            json.dumps(
                {
                    "branches": [b.get("branch") for b in manifest.get("branches", [])],
                    "manifest": str(Path(args.out) / "day4_base_manifest.json"),
                    "branch_selection_manifest": str(selection_manifest_path) if selection_manifest_path else None,
                    "branchc_evidence_packs": evidence_packs,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "build-branchc-social-trust-evidence-pack":
        from kgc_abm.experiments.branchc2_public_official import (
            build_branchc_formal_social_trust_evidence_pack,
        )

        configure_basic_logging("INFO")
        report = build_branchc_formal_social_trust_evidence_pack(args.run, args.out)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command == "validate-visibility":
        from kgc_abm.experiments.visibility_validation import validate_visibility_run

        configure_basic_logging("INFO")
        report = validate_visibility_run(
            args.run,
            args.out,
            strict_graph_semantic=bool(getattr(args, "strict_graph_semantic", False)),
            require_metadata_complete=bool(getattr(args, "require_metadata_complete", False)),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command == "validate-visibility-metadata":
        from kgc_abm.experiments.visibility_validation import validate_visibility_run

        configure_basic_logging("INFO")
        report = validate_visibility_run(args.run, args.out, strict_graph_semantic=True, require_metadata_complete=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command == "migrate-visibility-metadata":
        from kgc_abm.experiments.visibility_metadata_migration import migrate_visibility_metadata

        configure_basic_logging("INFO")
        report = migrate_visibility_metadata(args.checkpoint, args.out, args.report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command == "baseline-report":
        from kgc_abm.experiments.baseline_report import build_baseline_report

        configure_basic_logging("INFO")
        # v5.2: --csv-only and --no-figures are aliases that disable all
        # matplotlib usage so the data-first outputs are stable in
        # environments where the font cache is missing or headless
        # rendering is unreliable.
        skip_figures = bool(getattr(args, "csv_only", False) or getattr(args, "no_figures", False))
        result = build_baseline_report(
            args.run_dir,
            args.out,
            bin_minutes=args.bin_minutes,
            skip_figures=skip_figures,
            include_graph_viz=bool(getattr(args, "include_graph_viz", False)),
            expected_days=getattr(args, "expected_days", None),
            beneficiary_adjusted_occupancy=bool(getattr(args, "beneficiary_adjusted_occupancy", False)),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "graph-report":
        from kgc_abm.experiments.graph_report import build_graph_report

        configure_basic_logging("INFO")
        modes_raw = getattr(args, "mode", None) or getattr(args, "modes", "full,aggregate")
        modes = [m.strip() for m in str(modes_raw).split(",") if m.strip()]
        raw_checkpoints = str(getattr(args, "checkpoints", "day1,day2,day3"))
        if getattr(args, "expected_days", None) and raw_checkpoints == "day1,day2,day3":
            checkpoints = [f"day{d}" for d in range(1, int(args.expected_days) + 1)]
        else:
            checkpoints = [c.strip() for c in raw_checkpoints.split(",") if c.strip()]
        skip_figures = bool(getattr(args, "csv_only", False) or getattr(args, "no_figures", False))
        result = build_graph_report(
            args.run_dir,
            args.out,
            checkpoints=checkpoints,
            modes=modes,
            event_id=getattr(args, "event_id", None),
            layout_seed=int(getattr(args, "layout_seed", 42)),
            skip_figures=skip_figures,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    configure_basic_logging("INFO")
    sim = _load_checkpoint(args.checkpoint)
    if getattr(args, "config", None):
        sim.config = RuntimeConfig.from_yaml(args.config)
    if args.command != "validate-event":
        _reset_output_dir(sim, getattr(args, "out", None))

    if args.command == "resume-run":
        summary = _continue_simulation(sim, steps=args.steps, until_time=args.until_time, days=args.days)
        path = sim.checkpoints.save(sim, suffix="resumed")
        print(json.dumps({"saved_checkpoint": path, "summary": summary}, ensure_ascii=False, indent=2))
        return

    intervention = DeveloperIntervention()

    if args.command == "interview":
        # Stage 4.1: align the single interview command with interview-audit
        # memory modes. Text mode must not expose graph evidence cards, node ids,
        # edge ids, or typed subgraph evidence.
        from kgc_abm.developer.interview_audit import InterviewAuditor

        memory_mode = getattr(args, "memory_mode", "graph") or "graph"
        if getattr(args, "llm", False) and memory_mode == "graph":
            # Preserve the older --llm graph-state RAG path while tagging the
            # payload. The deterministic auditor remains the default.
            interviewer = AgentInterviewer()
            payload = interviewer.interview_llm(sim, args.agent, args.question)
            payload["memory_mode"] = "graph"
        else:
            auditor = InterviewAuditor(memory_mode=memory_mode)
            question = args.question or "浣犳帴涓嬫潵瑕佸仛浠€涔堬紵"
            payload = auditor.audit(sim, args.agent, question).to_dict()
        if args.save:
            dump_json(args.save, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.command == "export-neo4j":
        result = sim.neo4j_exporter.export_global(args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "rewind":
        _reset_output_dir(sim, args.out)
        for _ in range(args.steps):
            sim.step()
        sim.write_outputs()
        path = sim.checkpoints.save(sim, suffix=f"rewind_{args.steps:03d}")
        print(json.dumps({"saved_checkpoint": path, "current_round": sim.world.current_round}, ensure_ascii=False, indent=2))
        return

    if args.command == "validate-event":
        payload = load_json(args.event_json)
        if payload is None:
            raise FileNotFoundError(args.event_json)
        result = sim.validate_event_injection(payload)
        if args.out:
            out_path = Path(args.out)
            if out_path.suffix.lower() != ".json":
                out_path = ensure_dir(out_path) / "event_validation.json"
            dump_json(out_path, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "inject-event":
        payload = _inject_args(args)
        _reset_output_dir(sim, args.out)
        if hasattr(sim, "start_branch"):
            sim.start_branch(args.checkpoint, branch_id=payload.get("event_id"))
        if payload.get("events"):
            intervention.inject_compound_event(sim, payload)
        else:
            intervention.inject_route_event(
                sim,
                event_id=payload["event_id"],
                name=payload["name"],
                route_id=payload["route_id"],
                severity=payload.get("severity", "high"),
                start_at=payload["start_at"],
                end_at=payload.get("end_at"),
                reliability=float(payload.get("reliability", 0.3)),
                travel_time_multiplier=float(payload.get("travel_time_multiplier", 2.0)),
                description=payload.get("description", "Developer injected route disruption"),
            )
        sim.run_metadata.update({
            "branch_id": payload["event_id"],
            "parent_checkpoint_path": args.checkpoint,
            "injected_event_id": payload["event_id"],
            "injected_event_time": payload.get("start_at") or payload.get("event_time"),
            "branch_context": dict(getattr(sim, "branch_context", {}) or {}),
        })
        if args.continue_until:
            summary = _continue_simulation(sim, until_time=args.continue_until)
        else:
            summary = _continue_simulation(sim, steps=args.steps)
        path = sim.checkpoints.save(sim, suffix=f"inject_{payload['event_id']}")
        print(json.dumps({"saved_checkpoint": path, "event_id": payload["event_id"], "summary": summary}, ensure_ascii=False, indent=2))
        return

    if args.command == "post-public":
        message_id = intervention.post_public(sim, args.sender, args.channel, args.text, claim_id=args.claim_id)
        path = sim.checkpoints.save(sim, suffix=f"post_{message_id}")
        print(json.dumps({"saved_checkpoint": path, "message_id": message_id}, ensure_ascii=False, indent=2))
        return

    if args.command == "send-dm":
        message_id = intervention.send_private_message(sim, args.sender, args.recipient, args.text, claim_id=args.claim_id)
        path = sim.checkpoints.save(sim, suffix=f"dm_{message_id}")
        print(json.dumps({"saved_checkpoint": path, "message_id": message_id}, ensure_ascii=False, indent=2))
        return

    if args.command == "set-unavailable":
        intervention.set_agent_unavailable(sim, args.agent, args.until, args.note)
        path = sim.checkpoints.save(sim, suffix=f"unavail_{args.agent}")
        print(json.dumps({"saved_checkpoint": path, "agent": args.agent}, ensure_ascii=False, indent=2))
        return

    if args.command == "set-route":
        availability = None if args.availability is None else args.availability == "true"
        intervention.set_route_state(sim, args.route_id, availability=availability, reliability=args.reliability, travel_time_multiplier=args.travel_time_multiplier)
        path = sim.checkpoints.save(sim, suffix=f"route_{args.route_id}")
        print(json.dumps({"saved_checkpoint": path, "route_id": args.route_id}, ensure_ascii=False, indent=2))
        return

    if args.command == "set-facility":
        availability = None if args.availability is None else args.availability == "true"
        intervention.set_facility_state(sim, args.facility_id, availability=availability, contention=args.contention)
        path = sim.checkpoints.save(sim, suffix=f"facility_{args.facility_id}")
        print(json.dumps({"saved_checkpoint": path, "facility_id": args.facility_id}, ensure_ascii=False, indent=2))
        return


if __name__ == "__main__":
    main()
