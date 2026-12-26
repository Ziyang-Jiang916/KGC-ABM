#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize the 9-place / 13-route KGC-ABM community scenario.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--out", required=True, help="PNG or SVG path. The sibling format is also written.")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    raw = yaml.safe_load(Path(args.scenario).read_text(encoding="utf-8"))
    places = {place["id"]: place for place in raw.get("places", [])}
    layout_nodes = raw.get("layout", {}).get("nodes", [])
    coords = {item["place_id"]: (float(item["x"]), float(item["y"])) for item in layout_nodes}

    fig, ax = plt.subplots(figsize=(8, 6))
    for route in raw.get("routes", []):
        source = route["source_place"]
        target = route["target_place"]
        if source not in coords or target not in coords:
            continue
        x1, y1 = coords[source]
        x2, y2 = coords[target]
        ax.plot([x1, x2], [y1, y2], linewidth=1.6, alpha=0.75)
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ax.text(mx, my, route["id"].replace("route_", ""), fontsize=6, ha="center", va="center")

    for place_id, (x, y) in coords.items():
        place = places.get(place_id, {"name": place_id})
        ax.scatter([x], [y], s=240, zorder=3)
        ax.text(x, y + 0.035, place.get("name", place_id), fontsize=9, ha="center", va="bottom")
        ax.text(x, y - 0.045, place_id.replace("place_", ""), fontsize=7, ha="center", va="top")

    ax.set_title(f"{raw.get('metadata', {}).get('name', 'KGC-ABM scenario')} ({len(places)} places, {len(raw.get('routes', []))} routes)")
    ax.set_xlim(0.0, 0.9)
    ax.set_ylim(0.18, 0.92)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.35)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    sibling = out.with_suffix(".svg" if out.suffix.lower() != ".svg" else ".png")
    fig.savefig(sibling, dpi=200)
    print({"written": [str(out), str(sibling)]})


if __name__ == "__main__":
    main()
