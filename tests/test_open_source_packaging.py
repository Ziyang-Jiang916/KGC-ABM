from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = {
    "ARCHITECTURE.md",
    "GRAPH_SCHEMA.md",
    "NEO4J_EXPORT.md",
    "RUN_OUTPUTS.md",
}


def test_apache_license_and_notice_are_present():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    notice_text = (ROOT / "NOTICE").read_text(encoding="utf-8")

    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert "http://www.apache.org/licenses/" in license_text
    assert "KGC-ABM" in notice_text
    assert "Ziyang Jiang" in notice_text
    assert "Guangyao Chen" in notice_text
    assert "Zhao Xu" in notice_text


def test_project_metadata_declares_apache_2():
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'license = { text = "Apache-2.0" }' in metadata


def test_local_viewer_sources_are_ignored():
    ignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "viewer/sources.local.json" in ignore_text


def test_readme_has_preview_and_four_portable_videos():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "github.com/user-attachments/" not in text
    files = sorted((ROOT / "assets/videos").glob("*.mp4"))
    assert len(files) == 4
    for f in files + [ROOT / "assets/figures/kgc-abm-viewer-overview.png"]:
        assert f.stat().st_size > 0
        assert f.relative_to(ROOT).as_posix() in text
    assert "scripts/run_experiment.py --agents 72" in text
    assert "scripts/run_experiment.py --agents 24" in text


def test_tracked_files_exclude_runtime_and_secret_artifacts():
    tracked = [f.relative_to(ROOT).as_posix() for f in ROOT.rglob("*") if f.is_file() and not any(x in f.relative_to(ROOT).parts for x in (".git", ".venv", "__pycache__", ".pytest_cache", "outputs"))] if not (ROOT / ".git").exists() else subprocess.check_output(
        ["git", "ls-files"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    ).splitlines()
    forbidden = [
        path
        for path in tracked
        if path.endswith((".log", ".pyc", ".env")) and path != ".env.example"
    ]

    assert forbidden == []


def test_public_documentation_is_curated_and_english_only():
    docs_dir = ROOT / "docs"
    actual_docs = {
        path.relative_to(docs_dir).as_posix()
        for path in docs_dir.rglob("*.md")
    }

    assert actual_docs == PUBLIC_DOCS
    assert not (ROOT / "assets/figures/README.md").exists()
    assert not (ROOT / "assets/videos/README.md").exists()

    tracked_markdown = ["README.md", "REPRODUCIBILITY.md"] if not (ROOT / ".git").exists() else subprocess.check_output(
        ["git", "ls-files", "*.md"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    ).splitlines()
    public_files = {
        ROOT / path
        for path in tracked_markdown
        if (ROOT / path).is_file()
    }
    public_files.update({
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "viewer/README.md",
        *(docs_dir / name for name in sorted(PUBLIC_DOCS)),
    })
    forbidden_phrases = (
        "reviewer",
        "manuscript",
        "review-stage",
        "next-round",
        "paper reproduction",
        "decision packet",
        "action selection",
        "candidate action",
        "candidate construction",
        "constraint-aware",
        "decision context",
        "decision lineage",
        "decision modes",
        "decision backends",
        "agent decisions",
        "at each decision point",
        "openai-compatible decisions",
        "decisions: openai-compatible",
        "constraints, candidates",
    )
    for path in sorted(public_files):
        text = path.read_text(encoding="utf-8")
        assert re.search(r"[\u3400-\u9fff]", text) is None, path
        lowered = text.lower()
        for phrase in forbidden_phrases:
            assert phrase not in lowered, (path, phrase)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected_links = {f"docs/{name}" for name in PUBLIC_DOCS}
    actual_links = set(re.findall(r"\]\((docs/[^)]+\.md)\)", readme))
    assert actual_links == expected_links


def test_readme_retains_primary_usage_sections():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    required_sections = (
        "## Installation",
        "## Quick Start",
        "## Run the Baseline and Event Branches",
        "## Animation Viewer",
        "## License",
    )
    for section in required_sections:
        assert section in readme

    assert "python -m kgc_abm.cli run --config configs/smoke_test.yaml" in readme
    assert "configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml" in readme
    assert "--out outputs/routine_baseline" in readme
    assert "python -m kgc_abm.cli run-day8-branches" in readme
    for branch in (
        "A_route_disruption",
        "B_caregiver_unavailable",
        "C_public_claim_confirmation",
    ):
        assert branch in readme
    assert "python viewer/tools/serve_viewer.py --port 8765" in readme
    assert "[Apache License 2.0](LICENSE)" in readme
    assert "decision_packets/" not in readme
    assert "activated_subgraphs/" not in readme
