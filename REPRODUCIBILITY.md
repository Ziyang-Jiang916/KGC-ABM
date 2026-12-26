# Reproducing the 24- and 72-agent experiments

The combined release covers KGC-ABM in the seven-day community scenario
and the three Day-8 interventions. It excludes the Text-memory comparison,
14-day extensions and component ablations. The default Viewer uses four
24-agent playbacks. The recorded metrics below refer to KGC-ABM only.

## Source provenance

| Input | Revision | What is preserved |
|---|---|---|
| Original 24-agent run 001 | `12f70ef` | Original data-generating implementation |
| 24-agent runs 002 and 003 | `d11aa67` | Fixed-event protocol |
| 24-agent runs 004 and 005 | `93634eb` | Final 24-agent experiment tree |
| 72-agent runs 001 through 003 | `64a0da0` | Scale-specific scenario, configuration and simulation code |

The 24-agent simulation sources, configurations and scenarios match the
accepted 24-agent archive and the final experiment tree. The two repeat
revisions have the same file tree. The original paired runner included the
branch-output and stage-resume fix from `d239a39`. It depended on an external
comparison checkout and Git history. Here, `scripts/run_experiment.py`
provides a portable KGC-only entry point for fresh runs. It does not resume
interrupted runs or reproduce the paired scheduling infrastructure.

The 72-agent implementation is isolated under `scale72/`. The two scale-specific
simulation files are `experiments/branchc2_public_official.py` and
`experiments/day4_branches.py`. The scenario path in the 72-agent YAML is
relative to that directory. Both scales use the same map. The 72-agent
scenario adds households with their own identities, roles and tasks.

## Reading the results

In the combined ZIP, start with the files below in `results/`.

| File | Contents |
|---|---|
| `aggregate_metrics.csv` | Means and sample standard deviations across runs, by population and stage |
| `run_level_metrics.csv` | Denominators, completion counts, success rates, deadline slack and trace hashes |
| `daily_task_metrics.csv` | Days 1–7 of each baseline |
| `daily_graph_metrics.csv` | Graph sizes per baseline day and each Day-8 branch |
| `non_success_tasks.csv` | Tasks that missed the scoring criteria |
| `stage_times.csv` | Simulation windows and available wall-clock times in seconds |

Use `agents_24/run_001/baseline_7day/` as a starting point. The adjacent
`day8_A`, `day8_B` and `day8_C` directories describe alternative continuations,
each starting on May 11 at 06:00 in simulation time. Some internal filenames
retain the historical prefix "day4". The stage index and event timestamps
identify the actual Day-8 intervention.

Each stage contains a compact `simulation_summary.json`, selected analysis
tables, task timing and movement records, and any applicable branch audits.
Raw stage counters and some traces include inherited baseline history.
Use the Day-8 slice for branch scores. Do not add cumulative branch totals.
A task counts as successful if it was completed on time and did not finish
before the earliest permitted start. Delegated, superseded, cancelled and
future tasks are excluded as in the analysis script. The deadline slack
ratio is (latest finish minus completion time) divided by the task window,
clipped to [-0.5, 1.2] where the timestamps define a valid window.

Run `python scripts/verify_results.py` from the extracted project root to
verify SHA-256 hashes of the original task timing CSVs and independently
recompute the run-level and aggregate task metrics. No model calls are made.
Graph counts are provided as derived tables. The underlying checkpoints,
prompts, full model responses, debug logs and transient graph objects are
omitted. The compact archive cannot restart an archived simulation.

Simulation timestamps describe the modeled world. Wall-clock timestamps
describe the actual experiment, including provider latency. The original
24-agent run has no matching stage-timer record in the repeat ledger, so
its four wall-clock fields are blank. Runtime comparisons use only measured
stages. Some archived Branch B flags predate the repeat audit. Use the task
records for scoring. Model responses, route tie-breaking and graph identifiers
can vary between executions. Use the archived tables for the reported values.
