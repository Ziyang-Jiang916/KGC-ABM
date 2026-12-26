"""Python-native graph report generation for RC1.1.

This module provides lightweight checkpoint graph visualizations without Neo4j.
It intentionally uses only ``networkx`` and ``matplotlib`` for static figures and
keeps CSV/JSON outputs as the source of truth.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.utils import ensure_dir
from kgc_abm.experiments.reporting_utils import resolve_day_index

LOGGER = logging.getLogger(__name__)


DAY_ALIASES = {
    "day1": "checkpoint_day_01_end.json",
    "day_1": "checkpoint_day_01_end.json",
    "1": "checkpoint_day_01_end.json",
    "day2": "checkpoint_day_02_end.json",
    "day_2": "checkpoint_day_02_end.json",
    "2": "checkpoint_day_02_end.json",
    "day3": "checkpoint_day_03_end.json",
    "day_3": "checkpoint_day_03_end.json",
    "3": "checkpoint_day_03_end.json",
    "final": "checkpoint_final.json",
}

METADATA_FIELDS = [
    "branch_id",
    "event_id",
    "perturbation_id",
    "scenario_event_id",
    "created_by_branch",
    "created_at_sim_time",
    "agent_id",
    "decision_id",
    "packet_id",
    "task_id",
    "source_task_id",
    "replacement_task_id",
    "coordination_id",
    "claim_id",
    "route_event_id",
    "route_id",
    "communication_id",
    "evidence_node_ids",
    "evidence_edge_ids",
    "subgraph_node_ids",
    "subgraph_edge_ids",
]


SEMANTIC_CATEGORY_HINTS: list[tuple[str, list[str]]] = [
    ("Agent", ["Agent"]),
    ("Place/Facility", ["Place", "Facility", "Organization"]),
    ("Route/Resource", ["Route", "Resource"]),
    ("Task/Responsibility", ["Task", "Responsibility", "Obligation", "WorkShift"]),
    ("Decision/Plan", ["DecisionEpisode", "Plan", "Habit", "Reflection"]),
    ("Communication/Coordination", ["Message", "DirectMessage", "PublicPost", "InformationItem", "CoordinationEpisode", "CommunicationChannel"]),
    ("Claim/Belief/Event/Memory", ["KnowledgeClaim", "Belief", "Event", "Observation", "Memory"]),
    ("Household/Social", ["Household"]),
]

CATEGORY_ORDER = [
    "Agent",
    "Place/Facility",
    "Route/Resource",
    "Task/Responsibility",
    "Decision/Plan",
    "Communication/Coordination",
    "Claim/Belief/Event/Memory",
    "Household/Social",
    "Other",
]

LABEL_ABBREVIATIONS = {
    "Communication/Coordination": "Comm./Coord.",
    "Claim/Belief/Event/Memory": "Claim/Event/Memory",
    "Task/Responsibility": "Task/Resp.",
    "Decision/Plan": "Decision/Plan",
    "Place/Facility": "Place",
    "Route/ReliabilityBelief": "Route Belief",
    "Route/Resource": "Route/Resource",
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    except Exception as exc:
        LOGGER.warning("failed to read %s: %s", path, exc)
        return []


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _token_day_number(token: str, path: Path | None = None) -> int | None:
    text = str(token or "").strip().lower().replace("_", "")
    match = re.fullmatch(r"(?:day)?0*(\d+)", text)
    if match:
        return int(match.group(1))
    if path is not None:
        m = re.search(r"checkpoint_day_(\d+)_end", path.name)
        if m:
            return int(m.group(1))
    return None


def _checkpoint_path(run_dir: Path, token: str) -> Path:
    raw = token.strip()
    name = DAY_ALIASES.get(raw.lower(), raw)
    day_num = _token_day_number(raw)
    if day_num is not None:
        name = f"checkpoint_day_{day_num:02d}_end.json"
    path = Path(name)
    if path.is_absolute():
        return path
    if path.name == name and not str(path).startswith("checkpoints/"):
        return run_dir / "checkpoints" / name
    return run_dir / path


def _day_label(token: str, path: Path) -> str:
    day_num = _token_day_number(token, path)
    if day_num is not None:
        return f"Day {day_num}"
    return token


def _category(node: dict[str, Any]) -> str:
    labels = node.get("labels") or []
    if not isinstance(labels, list):
        labels = [str(labels)]
    label_set = {str(x) for x in labels}
    for category, hints in SEMANTIC_CATEGORY_HINTS:
        if any(h in label_set for h in hints):
            return category
    if labels:
        return str(labels[0])
    props = node.get("properties") or {}
    return str(props.get("type") or "Other")


def _load_checkpoint_graph(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = _read_json(path)
    graph = payload.get("graph") or {}
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    return (nodes if isinstance(nodes, list) else [], edges if isinstance(edges, list) else [])


def _maintenance_by_day(run_dir: Path) -> dict[int, dict[str, Any]]:
    rows = _read_csv(run_dir / "traces" / "maintenance_summary_by_day.csv")
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        day = resolve_day_index(row, time_keys=("day", "day_index", "sim_time", "timestamp", "time"))
        if day is None:
            continue
        out[day] = row
    return out


def _day_number(label: str) -> int | None:
    m = re.search(r"(\d+)", str(label))
    if m:
        return int(m.group(1))
    return None


def _stats_annotation(label: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]], previous: tuple[int, int] | None, maintenance: dict[int, dict[str, Any]]) -> str:
    node_count = len(nodes)
    edge_count = len(edges)
    if previous is None:
        node_delta = node_count
        edge_delta = edge_count
    else:
        node_delta = node_count - previous[0]
        edge_delta = edge_count - previous[1]
    lines = [label, f"Nodes: {node_count:,}", f"Edges: {edge_count:,}", f"Net new nodes: {node_delta:+,}", f"Net new edges: {edge_delta:+,}"]
    day = _day_number(label)
    m = maintenance.get(day or -1, {})
    if m:
        for key, display in [("reflections_created", "Reflections"), ("habits_updated", "Habits"), ("forgotten_items", "Forgotten")]:
            if key in m:
                lines.append(f"{display}: {m.get(key)}")
    return "\n".join(lines)


def _color_map(categories: Iterable[str]) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    observed = set(categories)
    cats = [cat for cat in CATEGORY_ORDER if cat in observed]
    cats.extend(sorted(observed - set(cats)))
    if not cats:
        cats = ["Other"]
    cmap = plt.get_cmap("tab20")
    return {cat: cmap(i % 20) for i, cat in enumerate(cats)}


RADIAL_LAYER_ORDER = {
    "Agent": 0,
    "Household/Social": 0,
    "Place/Facility": 0,
    "Task/Responsibility": 1,
    "Route/Resource": 1,
    "Decision/Plan": 2,
    "Communication/Coordination": 2,
    "Claim/Belief/Event/Memory": 2,
    "Other": 2,
}


def _node_sort_key(node: dict[str, Any]) -> tuple[int, str, str]:
    cat = _category(node)
    node_id = str(node.get("id") or "")
    return (RADIAL_LAYER_ORDER.get(cat, 2), cat, node_id)


def _fixed_radial_positions(nodes: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Deterministic fixed radial layout; no random or spring placement."""

    by_layer_cat: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for node in sorted(nodes, key=_node_sort_key):
        node_id = str(node.get("id") or "")
        if not node_id:
            continue
        cat = _category(node)
        layer = RADIAL_LAYER_ORDER.get(cat, 2)
        by_layer_cat[(layer, cat)].append(node)
    positions: dict[str, tuple[float, float]] = {}
    layer_radii = {0: 0.36, 1: 0.78, 2: 1.18, 3: 1.48}
    for layer in sorted({k[0] for k in by_layer_cat}):
        cats = sorted([cat for l, cat in by_layer_cat if l == layer], key=lambda c: (CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 999, c))
        total_nodes = sum(len(by_layer_cat[(layer, cat)]) for cat in cats) or 1
        cursor = 0.0
        for cat in cats:
            group = by_layer_cat[(layer, cat)]
            span = (2 * math.pi) * (len(group) / total_nodes)
            start = cursor
            cursor += span
            if len(group) == 1:
                angles = [start + span / 2]
            else:
                margin = min(span * 0.08, 0.08)
                usable = max(0.001, span - 2 * margin)
                angles = [start + margin + usable * (i / max(1, len(group) - 1)) for i in range(len(group))]
            base_radius = layer_radii.get(layer, 1.35)
            for i, (node, angle) in enumerate(zip(group, angles)):
                # tiny deterministic radial jitter by index avoids exact overlap in dense category arcs.
                radius = base_radius + (0.015 * ((i % 5) - 2))
                positions[str(node.get("id") or "")] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


def _category_radial_positions(categories: Iterable[str]) -> dict[str, tuple[float, float]]:
    cats = [cat for cat in CATEGORY_ORDER if cat in set(categories)]
    cats.extend(sorted(set(categories) - set(cats)))
    if not cats:
        return {}
    pos: dict[str, tuple[float, float]] = {}
    for i, cat in enumerate(cats):
        angle = 2 * math.pi * i / len(cats)
        layer = RADIAL_LAYER_ORDER.get(cat, 2)
        radius = {0: 0.72, 1: 1.04, 2: 1.32}.get(layer, 1.42)
        pos[cat] = (radius * math.cos(angle), radius * math.sin(angle))
    return pos


def _display_label(label: str) -> str:
    label = LABEL_ABBREVIATIONS.get(label, label)
    if len(label) <= 18:
        return label
    # Conservative wrap to avoid figure-edge clipping in static SVG/PNG.
    parts = label.replace("/", "/ ").split()
    lines: list[str] = []
    current = ""
    for part in parts:
        proposed = (current + " " + part).strip()
        if len(proposed) > 16 and current:
            lines.append(current)
            current = part
        else:
            current = proposed
    if current:
        lines.append(current)
    return "\n".join(lines[:3])


def _nx_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]):
    import networkx as nx

    g = nx.Graph()
    node_ids = set()
    for node in nodes:
        node_id = str(node.get("id") or "")
        if not node_id:
            continue
        cat = _category(node)
        g.add_node(node_id, category=cat)
        node_ids.add(node_id)
    for edge in edges:
        s = str(edge.get("source") or "")
        t = str(edge.get("target") or "")
        if s in node_ids and t in node_ids:
            g.add_edge(s, t, edge_type=str(edge.get("type") or ""))
    return g


def _draw_full_panel(
    ax,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    label: str,
    previous: tuple[int, int] | None,
    maintenance: dict[int, dict[str, Any]],
    seed: int,
    color_lookup: dict[str, Any],
    global_positions: dict[str, tuple[float, float]] | None = None,
) -> None:
    import networkx as nx

    g = _nx_graph(nodes, edges)
    ax.set_axis_off()
    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, f"No data for {label}", ha="center", va="center")
        return
    pos = {n: (global_positions or {}).get(n, (0.0, 0.0)) for n in g.nodes}
    missing_pos = [n for n, xy in pos.items() if xy == (0.0, 0.0) and n not in (global_positions or {})]
    if missing_pos:
        local_pos = _fixed_radial_positions(nodes)
        for n in missing_pos:
            pos[n] = local_pos.get(n, (0.0, 0.0))
    node_colors = [color_lookup.get(g.nodes[n].get("category", "Other"), "0.5") for n in g.nodes]
    edge_art = nx.draw_networkx_edges(g, pos, ax=ax, width=0.14, alpha=0.055)
    node_art = nx.draw_networkx_nodes(g, pos, ax=ax, node_size=4 if g.number_of_nodes() > 500 else 9, node_color=node_colors, linewidths=0)
    try:
        if edge_art is not None:
            edge_art.set_rasterized(True)
        if node_art is not None:
            node_art.set_rasterized(True)
    except Exception:
        pass
    ax.set_title(label, fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.08)
    ax.text(0.98, 0.98, _stats_annotation(label, nodes, edges, previous, maintenance), transform=ax.transAxes, va="top", ha="right", fontsize=7, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.82, "linewidth": 0.5})


def _render_full_graphs(out_dir: Path, checkpoint_payloads: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]], maintenance: dict[int, dict[str, Any]], *, seed: int, skip_figures: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"full_graph_outputs": [], "full_raw_graph_layout": "fixed_radial"}
    if skip_figures:
        result["warning"] = "skip_figures=True; full graph PNG/SVG not rendered"
        return result
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"error": f"matplotlib/networkx unavailable: {exc}", "full_raw_graph_layout": "fixed_radial"}
    categories = [_category(n) for _, nodes, _ in checkpoint_payloads for n in nodes]
    colors = _color_map(categories)
    # Use the last loaded checkpoint, normally Day7, to establish global coordinates.
    global_nodes: list[dict[str, Any]] = []
    for _label, nodes, edges in reversed(checkpoint_payloads):
        if nodes:
            global_nodes = nodes
            break
    global_positions = _fixed_radial_positions(global_nodes)
    previous: tuple[int, int] | None = None
    for idx, (label, nodes, edges) in enumerate(checkpoint_payloads):
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        _draw_full_panel(ax, nodes, edges, label, previous, maintenance, seed + idx, colors, global_positions)
        day_num = _day_number(label) or (idx + 1)
        png = out_dir / f"kgc_full_graph_overview_day{day_num}.png"
        svg = out_dir / f"kgc_full_graph_overview_day{day_num}.svg"
        fig.tight_layout()
        fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(svg, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        result["full_graph_outputs"].extend([str(png), str(svg)])
        previous = (len(nodes), len(edges))

    def _render_panel_set(payloads: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]], png_name: str, svg_name: str, title: str) -> None:
        if not payloads:
            return
        n = len(payloads)
        cols = min(4, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5.3 * cols, 4.7 * rows), constrained_layout=True)
        if not isinstance(axes, (list, tuple)):
            try:
                axes_flat = list(axes.ravel())
            except Exception:
                axes_flat = [axes]
        else:
            axes_flat = list(axes)
        previous_local: tuple[int, int] | None = None
        for idx, ax in enumerate(axes_flat):
            if idx >= len(payloads):
                ax.set_axis_off()
                continue
            label, nodes, edges = payloads[idx]
            _draw_full_panel(ax, nodes, edges, label, previous_local, maintenance, seed + idx, colors, global_positions)
            previous_local = (len(nodes), len(edges))
        fig.suptitle(title, fontsize=12)
        png = out_dir / png_name
        svg = out_dir / svg_name
        fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(svg, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        result["full_graph_outputs"].extend([str(png), str(svg)])

    _render_panel_set(checkpoint_payloads, "kgc_full_graph_overview_by_day.png", "kgc_full_graph_overview_by_day.svg", "Full raw KGC fixed radial layout by baseline day")
    _render_panel_set(checkpoint_payloads, "kgc_full_raw_graph_all_days_radial.png", "kgc_full_raw_graph_all_days_radial.svg", "Full raw KGC fixed radial layout: all baseline days")
    days = [(_day_number(label) or idx + 1, (label, nodes, edges)) for idx, (label, nodes, edges) in enumerate(checkpoint_payloads)]
    max_day = max([d for d, _payload in days], default=0)
    wanted = {1, 3, 5, max_day}
    key_payloads = [payload for d, payload in days if d in wanted]
    if not key_payloads:
        key_payloads = checkpoint_payloads
    _render_panel_set(key_payloads, "kgc_full_raw_graph_key_days_radial.png", "kgc_full_raw_graph_key_days_radial.svg", "Full raw KGC fixed radial layout: key baseline days")
    result["global_position_source_checkpoint"] = next((label for label, nodes, _edges in reversed(checkpoint_payloads) if nodes), "")
    result["global_positions_count"] = len(global_positions)
    return result


def _aggregate_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]):
    import networkx as nx

    node_cat: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for node in nodes:
        node_id = str(node.get("id") or "")
        if not node_id:
            continue
        cat = _category(node)
        node_cat[node_id] = cat
        counts[cat] += 1
    edge_counts: Counter[tuple[str, str]] = Counter()
    for edge in edges:
        s = node_cat.get(str(edge.get("source") or ""))
        t = node_cat.get(str(edge.get("target") or ""))
        if not s or not t:
            continue
        a, b = sorted([s, t])
        edge_counts[(a, b)] += 1
    g = nx.Graph()
    ordered_cats = [cat for cat in CATEGORY_ORDER if cat in counts]
    ordered_cats.extend(sorted(set(counts) - set(ordered_cats)))
    for cat in ordered_cats:
        g.add_node(cat, count=counts[cat])
    for (s, t), count in edge_counts.items():
        g.add_edge(s, t, weight=count)
    return g, counts, edge_counts


def _render_aggregate_panel(ax, label: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]], previous: tuple[int, int] | None, maintenance: dict[int, dict[str, Any]], colors: dict[str, Any], seed: int, fixed_pos: dict[str, tuple[float, float]] | None = None) -> tuple[Any, Counter[str], Counter[tuple[str, str]]]:
    import networkx as nx

    g, counts, edge_counts = _aggregate_graph(nodes, edges)
    ax.set_axis_off()
    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, f"No data for {label}", ha="center", va="center")
        return g, counts, edge_counts
    pos = {n: (fixed_pos or {}).get(n, (0.0, 0.0)) for n in g.nodes}
    missing = [n for n in g.nodes if n not in (fixed_pos or {})]
    if missing:
        fallback = _category_radial_positions(g.nodes)
        for n in missing:
            pos[n] = fallback.get(n, (0.0, 0.0))
    max_count = max(counts.values() or [1])
    sizes = [max(260, min(1250, 220 + 1150 * (counts[n] / max_count))) for n in g.nodes]
    widths = [max(0.45, min(4.2, 0.45 + 0.045 * g.edges[e].get("weight", 1))) for e in g.edges]
    nx.draw_networkx_edges(g, pos, ax=ax, width=widths, alpha=0.30)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=sizes, node_color=[colors.get(n, "0.5") for n in g.nodes], linewidths=0.5, edgecolors="white")
    labels = {n: f"{_display_label(n)}\n{counts[n]}" for n in g.nodes}
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=6.5)
    ax.set_title(label, fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.22)
    ax.text(0.98, 0.98, _stats_annotation(label, nodes, edges, previous, maintenance), transform=ax.transAxes, va="top", ha="right", fontsize=7, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.82, "linewidth": 0.5})
    return g, counts, edge_counts


def _render_aggregate_graphs(out_dir: Path, checkpoint_payloads: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]], maintenance: dict[int, dict[str, Any]], *, seed: int, skip_figures: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"aggregate_outputs": []}
    csv_rows: list[dict[str, Any]] = []
    # Precompute rows and category colors.
    all_categories = [_category(n) for _, nodes, _ in checkpoint_payloads for n in nodes]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        if not skip_figures:
            result["error"] = f"matplotlib/networkx unavailable: {exc}"
        plt = None  # type: ignore[assignment]
    colors = _color_map(all_categories) if not skip_figures and plt is not None else {}
    fixed_category_pos = _category_radial_positions(all_categories)
    previous: tuple[int, int] | None = None
    for idx, (label, nodes, edges) in enumerate(checkpoint_payloads):
        g, counts, edge_counts = _aggregate_graph(nodes, edges)
        day_num = _day_number(label) or idx + 1
        for (s, t), count in sorted(edge_counts.items()):
            csv_rows.append({
                "day": day_num,
                "source_category": s,
                "target_category": t,
                "edge_count": count,
                "source_node_count": counts.get(s, 0),
                "target_node_count": counts.get(t, 0),
                "total_nodes": len(nodes),
                "total_edges": len(edges),
            })
        if not skip_figures and plt is not None and len(checkpoint_payloads) <= 4:
            fig, ax = plt.subplots(figsize=(6.2, 5.0))
            _render_aggregate_panel(ax, label, nodes, edges, previous, maintenance, colors, seed, fixed_category_pos)
            png = out_dir / f"kgc_label_aggregate_day{idx+1}.png"
            svg = out_dir / f"kgc_label_aggregate_day{idx+1}.svg"
            fig.tight_layout()
            fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.18)
            fig.savefig(svg, bbox_inches="tight", pad_inches=0.18)
            plt.close(fig)
            result["aggregate_outputs"].extend([str(png), str(svg)])
        previous = (len(nodes), len(edges))
    aggregate_fieldnames = ["day", "source_category", "target_category", "edge_count", "source_node_count", "target_node_count", "total_nodes", "total_edges"]
    _write_csv(out_dir / "kgc_label_aggregate_by_day.csv", csv_rows, aggregate_fieldnames)
    _write_csv(out_dir / "kgc_label_aggregate_radial_by_day.csv", csv_rows, aggregate_fieldnames)
    result["aggregate_csv_rows"] = len(csv_rows)
    result["aggregate_outputs"].append(str(out_dir / "kgc_label_aggregate_by_day.csv"))
    result["aggregate_outputs"].append(str(out_dir / "kgc_label_aggregate_radial_by_day.csv"))
    result["label_aggregate_layout"] = "fixed_radial"
    if not skip_figures and plt is not None:
        fig, axes = plt.subplots(1, len(checkpoint_payloads), figsize=(6.0 * len(checkpoint_payloads), 5.0), constrained_layout=True)
        if len(checkpoint_payloads) == 1:
            axes = [axes]
        previous = None
        for idx, (ax, (label, nodes, edges)) in enumerate(zip(axes, checkpoint_payloads)):
            _render_aggregate_panel(ax, label, nodes, edges, previous, maintenance, colors, seed, fixed_category_pos)
            previous = (len(nodes), len(edges))
        fig.suptitle("Label-aggregated whole KGC by baseline day", fontsize=12)
        png = out_dir / "kgc_label_aggregate_by_day.png"
        svg = out_dir / "kgc_label_aggregate_by_day.svg"
        fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(svg, bbox_inches="tight", pad_inches=0.15)
        png_radial = out_dir / "kgc_label_aggregate_radial_by_day.png"
        svg_radial = out_dir / "kgc_label_aggregate_radial_by_day.svg"
        plt.close(fig)
        # The by-day aggregate panel already uses the fixed radial category coordinates.
        # Copy it to the explicit RC1.3 radial filenames instead of re-rendering.
        try:
            png_radial.write_bytes(png.read_bytes())
            svg_radial.write_bytes(svg.read_bytes())
        except Exception:
            pass
        result["aggregate_outputs"].extend([str(png), str(svg), str(png_radial), str(svg_radial)])
    return result


def _trace_rows_related_to_event(run_dir: Path, event_id: str) -> list[dict[str, Any]]:
    traces = run_dir / "traces"
    rows: list[dict[str, Any]] = []
    for path in sorted(traces.glob("*.csv")) if traces.is_dir() else []:
        for row in _read_csv(path):
            haystack = " ".join(str(v) for v in row.values())
            if event_id and event_id in haystack:
                item = {"source_trace": f"traces/{path.name}", **row}
                rows.append(item)
    return rows


def _build_event_subgraph_skeleton(run_dir: Path, out_dir: Path, event_id: str | None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _trace_rows_related_to_event(run_dir, event_id or "") if event_id else []
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    seen_nodes: set[str] = set()
    for row in rows:
        for field in ["agent_id", "task_id", "source_task_id", "replacement_task_id", "coordination_id", "claim_id", "route_event_id", "route_id", "communication_id", "decision_id", "packet_id"]:
            value = str(row.get(field) or "")
            if value and value not in seen_nodes:
                seen_nodes.add(value)
                node_rows.append({"node_id": value, "node_type": field, "source_trace": row.get("source_trace", ""), "event_id": event_id or ""})
        # Lightweight trace-derived edges.
        pairs = [("decision_id", "task_id", "DECISION_ABOUT_TASK"), ("coordination_id", "task_id", "COORDINATES_TASK"), ("communication_id", "coordination_id", "MESSAGE_FOR_COORDINATION"), ("claim_id", "route_id", "CLAIM_ABOUT_ROUTE")]
        for src_field, tgt_field, relation in pairs:
            src = str(row.get(src_field) or "")
            tgt = str(row.get(tgt_field) or "")
            if src and tgt:
                edge_rows.append({"source_id": src, "target_id": tgt, "relation": relation, "source_trace": row.get("source_trace", ""), "event_id": event_id or ""})
    _write_csv(out_dir / "event_subgraph_nodes.csv", node_rows, ["node_id", "node_type", "source_trace", "event_id"])
    _write_csv(out_dir / "event_subgraph_edges.csv", edge_rows, ["source_id", "target_id", "relation", "source_trace", "event_id"])
    manifest = {
        "mode": "event_subgraph",
        "event_id": event_id or "",
        "related_trace_rows": len(rows),
        "node_rows": len(node_rows),
        "edge_rows": len(edge_rows),
        "outputs": {
            "nodes_csv": "event_subgraph_nodes.csv",
            "edges_csv": "event_subgraph_edges.csv",
        },
        "warnings": [
            "PNG/SVG event-subgraph rendering is intentionally a skeleton; CSV/manifest extraction is available for post-processing."
        ],
        "metadata_fields_supported": METADATA_FIELDS,
    }
    (out_dir / "event_subgraph_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_graph_report(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    checkpoints: list[str] | None = None,
    modes: list[str] | None = None,
    event_id: str | None = None,
    layout_seed: int = 42,
    skip_figures: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    out_dir = ensure_dir(out_dir)
    modes = [m.strip() for m in (modes or ["full", "aggregate"]) if m.strip()]
    if "event_subgraph" in modes:
        return _build_event_subgraph_skeleton(run_dir, out_dir, event_id)
    checkpoints = checkpoints or ["day1", "day2", "day3"]
    maintenance = _maintenance_by_day(run_dir)
    payloads: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    missing: list[str] = []
    days_present: list[int] = []
    for token in checkpoints:
        cp = _checkpoint_path(run_dir, token)
        label = _day_label(token, cp)
        if not cp.is_file():
            missing.append(str(cp))
            payloads.append((label, [], []))
            continue
        nodes, edges = _load_checkpoint_graph(cp)
        payloads.append((label, nodes, edges))
        day_num = _day_number(label)
        if day_num is not None:
            days_present.append(day_num)
    loaded_count = len([1 for _label, nodes, edges in payloads if nodes or edges])
    result: dict[str, Any] = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "modes": modes,
        "checkpoints_requested": checkpoints,
        "checkpoints_loaded": loaded_count,
        "days_present": sorted(set(days_present)),
        "missing_checkpoints": missing,
        "skip_figures": skip_figures,
    }
    if loaded_count == 0:
        result["warnings"] = ["No checkpoint graph payloads were loaded; no-data panels were emitted when figures were requested."]
    if "full" in modes or "full_graph_overview" in modes:
        result.update(_render_full_graphs(out_dir, payloads, maintenance, seed=layout_seed, skip_figures=skip_figures))
    if "aggregate" in modes or "label_aggregate" in modes or "label_aggregate_whole_graph" in modes:
        result.update(_render_aggregate_graphs(out_dir, payloads, maintenance, seed=layout_seed, skip_figures=skip_figures))
    (out_dir / "graph_report_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
