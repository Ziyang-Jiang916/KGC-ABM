import functools
import json
import socketserver
import threading
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VIEWER = ROOT / "viewer"
REQUIRED_BUNDLE_SECTIONS = {
    "metadata",
    "map",
    "places",
    "routes",
    "agents",
    "frames",
    "travelSegments",
    "messages",
    "coordinationEvents",
    "routeEvents",
    "claimEvents",
    "scriptedChapters",
}


def test_viewer_layout_is_self_contained():
    for relative in (
        "index.html",
        "styles.css",
        "src/app.mjs",
        "src/playbackCore.mjs",
        "assets/community_map.png",
        "assets/map_calibration.json",
    ):
        assert (VIEWER / relative).is_file(), relative


def test_experiment_catalog_has_no_local_run_paths():
    catalog = json.loads((VIEWER / "experiments.json").read_text(encoding="utf-8"))
    experiments = catalog["experiments"]

    assert [item["id"] for item in experiments] == [
        "routine",
        "branch_a",
        "branch_b",
        "branch_c",
    ]
    assert all("runDir" not in item for item in experiments)
    assert all(item["bundle"].startswith("animation_data/") for item in experiments)


def test_prebuilt_animation_bundles_are_portable_and_complete():
    catalog = json.loads((VIEWER / "experiments.json").read_text(encoding="utf-8"))

    for experiment in catalog["experiments"]:
        bundle_path = VIEWER / experiment["bundle"]
        assert bundle_path.is_file(), bundle_path
        assert bundle_path.stat().st_size < 100 * 1024 * 1024

        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        assert REQUIRED_BUNDLE_SECTIONS <= set(bundle)
        assert bundle["metadata"]["id"] == experiment["id"]
        assert "runDir" not in bundle["metadata"]
        assert bundle["map"]["path"] == "assets/community_map.png"


def test_index_uses_versioned_assets_to_bypass_browser_cache():
    html = (VIEWER / "index.html").read_text(encoding="utf-8")

    assert 'href="styles.css?v=' in html
    assert 'src="src/app.mjs?v=' in html


def test_app_starts_in_light_mode_without_persisted_browser_theme():
    app_source = (VIEWER / "src" / "app.mjs").read_text(encoding="utf-8")

    assert 'applyTheme("light")' in app_source
    assert "localStorage" not in app_source


def test_viewer_server_sends_no_store_cache_headers():
    from viewer.tools.serve_viewer import QuietHandler

    handler = functools.partial(QuietHandler, directory=str(ROOT))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/viewer/styles.css"
            with urllib.request.urlopen(url, timeout=5) as response:
                cache_control = response.headers.get("Cache-Control", "")
                pragma = response.headers.get("Pragma", "")
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert "no-store" in cache_control
    assert pragma == "no-cache"
