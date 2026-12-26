# Architecture

KGC-ABM separates the simulation environment, graph-based state, agent
modeling, state evolution, observability, and presentation. The same framework
can run with deterministic heuristics, a mock runtime, or an OpenAI-compatible
model.

## Components

| Component | Location | Responsibility |
|---|---|---|
| Environment | `src/kgc_abm/environment/` | Scenario state, routes, facilities, events, and communication channels |
| Simulation engine | `src/kgc_abm/sim/` | Time progression, agent scheduling, behavior execution, state transitions, checkpoints, and output writing |
| Graph model | `src/kgc_abm/graph/`, `src/kgc_abm/model/` | Property-graph storage, agent perspectives, typed records, and graph export |
| Agent modeling | `src/kgc_abm/agent/` | Graph-grounded perception, planning, communication, coordination, and adaptive behavior |
| Graph maintenance | `src/kgc_abm/maintenance/` | Belief revision, reflection, consolidation, and archival operations |
| Analysis and observability | `src/kgc_abm/analysis/`, `src/kgc_abm/observability/` | Structured traces, metrics, and diagnostics |
| Scenario workflows | `src/kgc_abm/experiments/` | Baseline, event-branch, reporting, and validation workflows |
| Animation Viewer | `viewer/` | Browser-based playback of compact simulation bundles |

## Runtime Flow

```text
scenario configuration
        |
        v
environment and graph initialization
        |
        v
event processing and perspective updates
        |
        v
graph-grounded agent activity and interaction
        |
        v
environment and graph co-evolution
        |
        v
traces, checkpoints, summaries, and exports
```

During each simulation cycle, agents interpret current conditions through
graph-grounded perspectives, carry out routines, coordinate responsibilities,
communicate information, and adapt to events. Resulting changes are applied to
the environment and reflected in the evolving graph state.

## State Boundaries

- The environment is authoritative for simulation time, movement, facilities,
  and event effects.
- The property graph stores structured world state and agent-specific belief
  overlays.
- Agent runtimes operate on structured, perspective-aware graph views exposed
  by the framework rather than unrestricted access to the complete graph.
- Generated run directories are external artifacts and are not part of the
  source tree.

See [Graph Schema](GRAPH_SCHEMA.md) for the stable graph model and
[Run Outputs](RUN_OUTPUTS.md) for generated artifacts.
