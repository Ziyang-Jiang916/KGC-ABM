# KGC-ABM

**[Download code and results (ZIP)](https://github.com/Ziyang-Jiang916/KGC-ABM/releases/download/tkde-v1.0/KGC-ABM-24-72.zip)** · [Release notes and checksum](https://github.com/Ziyang-Jiang916/KGC-ABM/releases/tag/tkde-v1.0) · [Paper](https://doi.org/10.1109/TKDE.2026.3762478) · [Reproducibility](REPRODUCIBILITY.md)

KGC-ABM is a Python framework for agent-based modeling. A knowledge graph
tracks places, tasks, relationships and events as a simulated community
changes over time. The experiments follow 24 or 72 residents through seven
days of daily routines, then explore three alternative events on Day 8.

![KGC-ABM Animation Viewer showing the 24-agent community](assets/figures/kgc-abm-viewer-overview.png)

## Quick Start

Download and extract **KGC-ABM-24-72.zip** above. Open a terminal in the
extracted `KGC-ABM` folder, where `README.md` and `scripts/` are located.
Use Python 3.10 or newer. The following two commands use only the Python
standard library and require no API key.

**Check the published results** in a few seconds.

```bash
python scripts/verify_results.py
```

A successful check reports 32 trace hashes, 32 stage scores and 8 aggregate
rows. Open `results/aggregate_metrics.csv` for the summary or
`results/stage_times.csv` for simulation windows and measured runtimes.

**Explore the community** in your browser.

```bash
python viewer/tools/serve_viewer.py --port 8765
```

Open [the local Viewer](http://127.0.0.1:8765/viewer/), select a scenario
and press Play. Stop the server with Ctrl+C.

> **Which download?** The combined ZIP includes the experimental results.
> A Git clone and GitHub's automatic source archives include the simulation
> code, videos and Viewer. Use the combined ZIP for `scripts/verify_results.py`.

## Animation Viewer

The Viewer replays four recorded 24-agent scenarios. Scrub the timeline,
select an agent or turn on route overlays to see how an event unfolds.
The [Viewer guide](viewer/README.md) explains how to build playback bundles.

### Routine baseline

Follow residents through seven days of school trips, work and household routines.

https://github.com/user-attachments/assets/4014a856-39b5-4a52-be99-8aed3a0a6f4a

### Day 8 branches

Expand a scenario to watch the replay.

<details>
<summary><strong>Branch A · Route disruption</strong></summary>

See how residents replan their trips after a route disruption.

https://github.com/user-attachments/assets/90995c60-775d-4040-a49b-a92b5f3af9e1

</details>

<details>
<summary><strong>Branch B · Caregiver handoff</strong></summary>

Watch a household arrange for another caregiver to take over.

https://github.com/user-attachments/assets/04bda4ab-7e5d-4090-b26e-02c39a3cd5c7

</details>

<details>
<summary><strong>Branch C · Public claim confirmation</strong></summary>

Follow a public claim as it spreads before formal confirmation.

https://github.com/user-attachments/assets/3299b232-6eb1-425d-84d1-b5b3a88b589f

</details>

**MP4 files** · [Baseline](assets/videos/kgc-abm-routine-baseline.mp4) · [Branch A](assets/videos/kgc-abm-branch-a-route-disruption.mp4) · [Branch B](assets/videos/kgc-abm-branch-b-caregiver-handoff.mp4) · [Branch C](assets/videos/kgc-abm-branch-c-public-claim-confirmation.mp4)

On GitHub, open a file above and select **Download raw file**. For offline
playback, open the MP4 files in `assets/videos/`.

## Installation

To run a new simulation, use the extracted project or clone the repository.

```bash
git clone https://github.com/Ziyang-Jiang916/KGC-ABM.git
cd KGC-ABM
```

Create a virtual environment in the project root.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on macOS and Linux. Then install the package.

```bash
python -m pip install -e ".[test]"
python -m kgc_abm.cli --help
```

### Run a one-day example offline

The smoke test uses a mock provider and 24 agents. No API key is needed.

```bash
python -m kgc_abm.cli run --config configs/smoke_test.yaml --out outputs/smoke_run
```

Inspect `outputs/smoke_run/run_summary.json` and the CSV files in
`outputs/smoke_run/traces/`. To check the 72-agent scenario and the three
branch mechanisms without model calls, run the following from the project root.

```bash
cd scale72
python scripts/scale72/verify_offline.py
cd ..
```

## Run the Baseline and Event Branches

Choose a scale and preview the four commands for one run. These commands
print a plan without starting the simulation.

```bash
python scripts/run_experiment.py --agents 24 --out outputs/run24
python scripts/run_experiment.py --agents 72 --out outputs/run72
```

### Start a model-backed run

1. Set `KGC_ABM_API_KEY` and `KGC_ABM_BASE_URL` in your shell for an
   OpenAI-compatible service. See [the example variables](.env.example).
   Keep credentials private.
2. Check the model name in the [24-agent config](configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml)
   or the [72-agent config](scale72/configs/scale72/kgc_abm_72_7day.yaml).
   The recorded experiments used `qwen3.6-plus` at temperature `0.1`.
3. Choose **one** command below and use a new output directory for each run.
   **`--execute` makes billable API calls.** Full runs can take hours and
   create large checkpoints and local prompt logs.

```bash
python scripts/run_experiment.py --agents 24 --out outputs/run24 --execute
python scripts/run_experiment.py --agents 72 --out outputs/run72 --execute
```

Each run creates `baseline_7day/` and three independent continuations
(`day8_A/`, `day8_B/`, `day8_C/`) from the same Day-7 checkpoint. Each
continuation models one alternative Day 8. The launcher keeps the two
simulation implementations separate and never writes to `results/`.

<details>
<summary>Run the 24-agent baseline and branches manually in PowerShell</summary>

The following commands also make model calls. Run the baseline first.

```powershell
python -m kgc_abm.cli run `
  --config configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml `
  --out outputs/routine_baseline `
  --prompt-logging --audit-bundle
```

```powershell
python -m kgc_abm.cli run-day8-branches `
  --base-checkpoint outputs/routine_baseline/checkpoints/checkpoint_day_07_end.json `
  --config configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml `
  --out outputs/event_branches `
  --branches A_route_disruption B_caregiver_unavailable C_public_claim_confirmation `
  --prompt-logging --audit-bundle
```

</details>

## Experiment coverage

| Community | Independent runs | Baseline | Day-8 branches | Total stages |
|---|---:|---|---|---:|
| 24 agents | 5 | Days 1–7 | A, B, C per run | 20 |
| 72 agents | 3 | Days 1–7 | A, B, C per run | 12 |

The combined archive contains selected KGC-ABM task and movement traces,
branch audits, timings and graph statistics. New model calls can yield
different responses. The archived traces let you check the reported task
metrics without rerunning the model. Checkpoints and raw model logs are
excluded, so the archive cannot resume historical simulations.

This release covers the baseline and Day-8 KGC-ABM experiments. The
Text-memory comparison, 14-day extensions and ablation studies are outside
its scope. See [Reproducibility](REPRODUCIBILITY.md) for the exact scoring
rules, source revisions and timing coverage.

## Development

Run `python -m pytest -q` for the default Python test suite. With Node.js
installed, run `node viewer/tests/playback_core.test.mjs` for playback tests.

[Architecture](docs/ARCHITECTURE.md) · [Graph schema](docs/GRAPH_SCHEMA.md) · [Run outputs](docs/RUN_OUTPUTS.md) · [Neo4j export](docs/NEO4J_EXPORT.md) · [Contributing](CONTRIBUTING.md)

## Citation

Ziyang Jiang, Guangyao Chen, and Zhao Xu. “KGC-ABM: A Knowledge-Graph-Centered
Framework for Agent-Based Modeling.” *IEEE Transactions on Knowledge and Data
Engineering*. [doi:10.1109/TKDE.2026.3762478](https://doi.org/10.1109/TKDE.2026.3762478).

## License

The software uses the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution. The [Viewer bundles](viewer/animation_data/LICENSE_DATA.txt)
and selected results in the combined archive use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
