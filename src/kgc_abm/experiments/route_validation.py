"""Route-id resolution and validation utilities for Day4 branch outputs.

This module is intentionally small and dependency-light so it can be reused
from branch materialization, comparison, and tests. The key invariant is that
any route id written to branch traces must be present in the scenario route
registry unless the row explicitly declares the value as virtual/not applicable
and documents why.
"""
from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.utils import dump_json, load_json


ROUTE_ID_FIELDS: set[str] = {
    "route_id",
    "route_ids",
    "selected_route_id",
    "selected_route_ids",
    "candidate_route_id",
    "candidate_route_ids",
    "alternative_route_id",
    "alternative_route_ids",
    "excluded_route_id",
    "excluded_route_ids",
    "downweighted_route_id",
    "downweighted_route_ids",
    "excluded_or_downweighted_route_id",
    "excluded_or_downweighted_route_ids",
    "used_route_id",
    "used_route_ids",
    "detour_route_id",
    "detour_route_ids",
    "disrupted_route_id",
    "disrupted_route_ids",
    "normalized_route_id",
    "normalized_route_ids",
    "affected_route_id",
    "affected_route_ids",
    "direct_route_id",
    "related_route_id",
    "related_route_ids",
    "route_disruption_route_id",
    "target_route_id",
    "target_route_ids",
    "target_route_ids_used",
}

DAY4_ROUTE_VALIDATION_FILES: tuple[str, ...] = (
    "traces/route_candidate_trace.csv",
    "traces/decision_trace.csv",
    "traces/claim_response_trace.csv",
    "day4_A_route_response_audit.csv",
    "day4_c_claim_response_summary.csv",
)

COMPARISON_ROUTE_VALIDATION_FILES: tuple[str, ...] = (
    "day4_route_decisions_by_branch.csv",
    "route_response_comparison.csv",
    "day4_claim_response_summary.csv",
    "claim_response_comparison.csv",
)

_ROUTE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])route_[A-Za-z0-9_]+")


class RouteValidationError(ValueError):
    """Raised when branch outputs contain route ids outside the registry."""


class RouteResolutionError(ValueError):
    """Raised when an endpoint route cannot be resolved from the registry."""


@dataclass(frozen=True)
class RouteResolution:
    route_id: str
    source_place: str
    target_place: str
    registry_source_place: str
    registry_target_place: str
    direction: str

    def to_dict(self) -> dict[str, str]:
        return {
            "route_id": self.route_id,
            "source_place": self.source_place,
            "target_place": self.target_place,
            "registry_source_place": self.registry_source_place,
            "registry_target_place": self.registry_target_place,
            "direction": self.direction,
        }


@dataclass
class RouteValidationReport:
    registry_route_count: int
    checked_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    checked_values: int = 0
    invalid_values: list[dict[str, Any]] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.invalid_values

    def extend(self, other: "RouteValidationReport") -> None:
        self.checked_files.extend(other.checked_files)
        self.missing_files.extend(other.missing_files)
        self.checked_values += other.checked_values
        self.invalid_values.extend(other.invalid_values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "registry_route_count": self.registry_route_count,
            "checked_files": self.checked_files,
            "missing_files": self.missing_files,
            "checked_values": self.checked_values,
            "invalid_values": self.invalid_values,
        }


def build_route_registry(source: Any = None) -> dict[str, dict[str, Any]]:
    """Build a normalized route registry from a simulation/checkpoint/scenario.

    Accepted inputs include KGCSimulation-like objects, EnvironmentModel-like
    objects, checkpoint dictionaries, raw scenario dictionaries, route-def
    dictionaries, or paths to JSON/YAML-ish checkpoint/scenario snapshots. YAML
    parsing is attempted only if PyYAML is available.
    """

    payload = source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_file():
            if path.suffix.lower() == ".json":
                payload = load_json(path)
            else:
                text = path.read_text(encoding="utf-8")
                try:
                    import yaml  # type: ignore

                    payload = yaml.safe_load(text)
                except Exception:
                    payload = {}

    # KGCSimulation-like object.
    world = getattr(payload, "world", None)
    if world is not None:
        registry = build_route_registry(world)
        if registry:
            return registry

    # EnvironmentModel-like object.
    route_defs = getattr(payload, "route_defs", None)
    if isinstance(route_defs, dict) and route_defs:
        return _registry_from_route_defs(route_defs)
    route_states = getattr(payload, "route_states", None)
    if isinstance(route_states, dict) and route_states:
        return _registry_from_route_defs({rid: _route_state_to_dict(state) for rid, state in route_states.items()})

    if isinstance(payload, dict):
        # Checkpoint shape: {world: {route_defs: ...}}.
        world_payload = payload.get("world") or payload.get("environment") or {}
        if isinstance(world_payload, dict):
            if isinstance(world_payload.get("route_defs"), dict):
                return _registry_from_route_defs(world_payload["route_defs"])
            if isinstance(world_payload.get("route_states"), dict):
                return _registry_from_route_defs(world_payload["route_states"])
        # Raw scenario shape: {routes: [{id, source_place, target_place, ...}]}.
        if isinstance(payload.get("routes"), list):
            return _registry_from_route_list(payload["routes"])
        # Direct route_defs mapping.
        if payload and all(isinstance(v, dict) for v in payload.values()):
            if any(str(k).startswith("route_") for k in payload.keys()):
                return _registry_from_route_defs(payload)

    return {}


def _route_state_to_dict(state: Any) -> dict[str, Any]:
    if hasattr(state, "to_dict"):
        try:
            return dict(state.to_dict())
        except Exception:
            pass
    return {
        "route_id": getattr(state, "route_id", ""),
        "source_place": getattr(state, "source_place", ""),
        "target_place": getattr(state, "target_place", ""),
        "base_travel_minutes": getattr(state, "base_travel_minutes", ""),
    }


def _registry_from_route_defs(route_defs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    for rid, route in route_defs.items():
        if not rid:
            rid = str(route.get("id") or route.get("route_id") or "")
        rid = str(rid)
        if not rid:
            continue
        item = dict(route)
        item.setdefault("id", rid)
        item.setdefault("route_id", rid)
        registry[rid] = item
    return registry


def _registry_from_route_list(routes: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    for route in routes:
        rid = str(route.get("id") or route.get("route_id") or "")
        if not rid:
            continue
        item = dict(route)
        item.setdefault("id", rid)
        item.setdefault("route_id", rid)
        registry[rid] = item
    return registry


def resolve_route_id_by_endpoints(
    registry: dict[str, dict[str, Any]],
    source_place: str,
    target_place: str,
    *,
    allow_reverse: bool = True,
) -> RouteResolution:
    """Resolve a route id by endpoints, using reverse edge only if needed.

    The simulator pathfinder treats route edges as effectively undirected while
    preserving the route id defined in the scenario registry. Therefore, a
    request for Market Square -> Office Hub resolves to the existing
    ``route_office_market`` with ``direction='reverse'``.
    """

    source_place = str(source_place or "")
    target_place = str(target_place or "")
    for rid, route in registry.items():
        src = str(route.get("source_place") or "")
        dst = str(route.get("target_place") or "")
        if src == source_place and dst == target_place:
            return RouteResolution(rid, source_place, target_place, src, dst, "forward")
    if allow_reverse:
        for rid, route in registry.items():
            src = str(route.get("source_place") or "")
            dst = str(route.get("target_place") or "")
            if src == target_place and dst == source_place:
                return RouteResolution(rid, source_place, target_place, src, dst, "reverse")
    available = ", ".join(
        f"{rid}({r.get('source_place')}->{r.get('target_place')})"
        for rid, r in sorted(registry.items())
    )
    raise RouteResolutionError(
        f"No route registry entry resolves {source_place}->{target_place}; available routes: {available}"
    )


def resolve_route_path_by_endpoints(
    registry: dict[str, dict[str, Any]],
    segments: Iterable[tuple[str, str]],
    *,
    allow_reverse: bool = True,
) -> list[RouteResolution]:
    return [
        resolve_route_id_by_endpoints(registry, src, dst, allow_reverse=allow_reverse)
        for src, dst in segments
    ]


def extract_route_tokens(value: Any) -> list[str]:
    """Extract route-like tokens from nested values or CSV cell text."""

    tokens: list[str] = []
    if value is None:
        return tokens
    if isinstance(value, dict):
        for nested in value.values():
            tokens.extend(extract_route_tokens(nested))
        return _dedupe(tokens)
    if isinstance(value, (list, tuple, set)):
        for item in value:
            tokens.extend(extract_route_tokens(item))
        return _dedupe(tokens)
    text = str(value).strip()
    if not text:
        return tokens
    lowered = text.lower()
    if lowered in {"null", "none", "nan", "not_applicable", "n/a", "na"}:
        return tokens
    # Parse literal list/dict strings first to avoid tokenizing punctuation.
    if text[:1] in "[{(" and text[-1:] in "]})":
        try:
            literal = ast.literal_eval(text)
            if literal is not value:
                return extract_route_tokens(literal)
        except Exception:
            pass
    return _dedupe(_ROUTE_TOKEN_RE.findall(text))


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(v for v in values if v))


def validate_route_ids_in_rows(
    rows: Iterable[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    source_label: str,
    fail_on_error: bool = False,
) -> RouteValidationReport:
    report = RouteValidationReport(registry_route_count=len(registry), checked_files=[source_label])
    valid_ids = set(registry.keys())
    for row_index, row in enumerate(rows, start=2):  # csv header is line 1
        if not isinstance(row, dict):
            continue
        for field, value in row.items():
            if field not in ROUTE_ID_FIELDS:
                continue
            for token in extract_route_tokens(value):
                report.checked_values += 1
                if token in valid_ids:
                    continue
                if _row_allows_virtual_route(row, field, token):
                    continue
                report.invalid_values.append({
                    "source": source_label,
                    "row": row_index,
                    "field": field,
                    "route_id": token,
                    "notes": row.get("notes") or row.get("validation_notes") or "",
                })
    if fail_on_error and report.invalid_values:
        raise RouteValidationError(_format_validation_error(report))
    return report


def _row_allows_virtual_route(row: dict[str, Any], field: str, token: str) -> bool:
    route_kind = " ".join(
        str(row.get(k) or "")
        for k in (
            "route_kind",
            "route_id_kind",
            "route_status",
            "route_id_status",
            f"{field}_kind",
            f"{field}_status",
        )
    ).lower()
    notes = str(row.get("notes") or row.get("validation_notes") or row.get("reason") or "").lower()
    marker_text = route_kind + " " + notes
    return (
        ("virtual_route" in marker_text or "virtual route" in marker_text or "not_applicable" in marker_text or "not applicable" in marker_text)
        and bool(notes.strip())
    )


def validate_route_ids_in_csv(
    path: Path,
    registry: dict[str, dict[str, Any]],
    *,
    fail_on_error: bool = False,
) -> RouteValidationReport:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
    return validate_route_ids_in_rows(rows, registry, source_label=str(path), fail_on_error=fail_on_error)


def validate_route_ids_in_json(
    path: Path,
    registry: dict[str, dict[str, Any]],
    *,
    fail_on_error: bool = False,
) -> RouteValidationReport:
    payload = load_json(path)
    report = RouteValidationReport(registry_route_count=len(registry), checked_files=[str(path)])
    valid_ids = set(registry.keys())

    def walk(obj: Any, key: str = "", loc: str = "$", sibling: dict[str, Any] | None = None) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, str(k), f"{loc}.{k}", obj)
            return
        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                walk(item, key, f"{loc}[{idx}]", sibling)
            return
        if key not in ROUTE_ID_FIELDS:
            return
        for token in extract_route_tokens(obj):
            report.checked_values += 1
            if token in valid_ids:
                continue
            if sibling and _row_allows_virtual_route(sibling, key, token):
                continue
            report.invalid_values.append({
                "source": str(path),
                "row": loc,
                "field": key,
                "route_id": token,
                "notes": (sibling or {}).get("notes", "") if isinstance(sibling, dict) else "",
            })

    walk(payload)
    if fail_on_error and report.invalid_values:
        raise RouteValidationError(_format_validation_error(report))
    return report


def validate_route_ids_in_file(
    path: Path,
    registry: dict[str, dict[str, Any]],
    *,
    fail_on_error: bool = False,
) -> RouteValidationReport:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return validate_route_ids_in_csv(path, registry, fail_on_error=fail_on_error)
    if path.suffix.lower() == ".json":
        return validate_route_ids_in_json(path, registry, fail_on_error=fail_on_error)
    return RouteValidationReport(registry_route_count=len(registry), checked_files=[str(path)])


def validate_day4_branch_output(
    branch_dir: str | Path,
    registry: dict[str, dict[str, Any]],
    *,
    fail_on_error: bool = True,
    write_summary: bool = True,
) -> RouteValidationReport:
    branch_dir = Path(branch_dir)
    report = RouteValidationReport(registry_route_count=len(registry))
    files: list[Path] = [branch_dir / rel for rel in DAY4_ROUTE_VALIDATION_FILES]
    checkpoint_dir = branch_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        # Validate day-end/final checkpoints where practical. This catches
        # materialized trace rows serialized into checkpoints without scanning
        # unrelated generated artifacts.
        files.extend(sorted(checkpoint_dir.glob("checkpoint_day_*_end.json")))
        final = checkpoint_dir / "checkpoint_final.json"
        if final.is_file():
            files.append(final)
    for path in files:
        if not path.is_file():
            report.missing_files.append(str(path))
            continue
        file_report = validate_route_ids_in_file(path, registry, fail_on_error=False)
        report.extend(file_report)
    if write_summary:
        dump_json(branch_dir / "route_validation_summary.json", report.to_dict())
    if fail_on_error and report.invalid_values:
        raise RouteValidationError(_format_validation_error(report))
    return report


def validate_day4_comparison_output(
    comparison_dir: str | Path,
    registry: dict[str, dict[str, Any]],
    *,
    fail_on_error: bool = True,
    write_summary: bool = True,
) -> RouteValidationReport:
    comparison_dir = Path(comparison_dir)
    report = RouteValidationReport(registry_route_count=len(registry))
    for rel in COMPARISON_ROUTE_VALIDATION_FILES:
        path = comparison_dir / rel
        if not path.is_file():
            report.missing_files.append(str(path))
            continue
        report.extend(validate_route_ids_in_file(path, registry, fail_on_error=False))
    if write_summary:
        dump_json(comparison_dir / "route_validation_summary.json", report.to_dict())
    if fail_on_error and report.invalid_values:
        raise RouteValidationError(_format_validation_error(report))
    return report


def load_route_registry_from_branch_dir(branch_dir: str | Path) -> dict[str, dict[str, Any]]:
    branch_dir = Path(branch_dir)
    # Prefer checkpoint snapshots because they reflect the actual run registry.
    checkpoint_dir = branch_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        for candidate in [
            *sorted(checkpoint_dir.glob("checkpoint_day_*_end.json")),
            checkpoint_dir / "checkpoint_final.json",
            checkpoint_dir / "checkpoint_day_03_end.json",
        ]:
            if candidate.is_file():
                registry = build_route_registry(candidate)
                if registry:
                    return registry
    for candidate in (branch_dir / "scenario_snapshot.json", branch_dir / "scenario_snapshot.yaml"):
        if candidate.is_file():
            registry = build_route_registry(candidate)
            if registry:
                return registry
    return {}


def _format_validation_error(report: RouteValidationReport) -> str:
    previews = []
    for item in report.invalid_values[:10]:
        previews.append(
            f"{item.get('source')} row={item.get('row')} field={item.get('field')} route_id={item.get('route_id')}"
        )
    extra = "" if len(report.invalid_values) <= 10 else f"; +{len(report.invalid_values) - 10} more"
    return "Invalid route id(s) found in Day4 route outputs: " + "; ".join(previews) + extra
