# Run Outputs

Each simulation writes a self-contained directory selected with `--out`.
Exact files depend on the configuration and enabled export options.

```text
<run>/
  run_summary.json
  RUN_README.md
  checkpoints/
  traces/
  analysis/
  decision_packets/
  activated_subgraphs/
  exports/
  audit_bundle/            optional
```

## Main Artifacts

| Path | Purpose |
|---|---|
| `run_summary.json` | Run-level configuration, outcome metrics, and graph statistics |
| `RUN_README.md` | Generated manifest for the completed run |
| `checkpoints/` | Serializable simulation states used for continuation and event branches |
| `traces/` | Time-ordered records for agent activity, tasks, movement, beliefs, coordination, maintenance, and graph changes |
| `analysis/` | Aggregated diagnostics derived from the run traces |
| `decision_packets/` | Structured runtime records linking graph evidence, agent state, and processing results |
| `activated_subgraphs/` | Graph views materialized during agent processing |
| `exports/` | Graph snapshots and Neo4j-compatible export bundles |

JSON files preserve nested structures. CSV fields containing lists or objects
are serialized as strings for compatibility with common analysis tools.

## Audit Bundle

Passing `--audit-bundle` creates `audit_bundle/`, a compact derivative of the
main run artifacts. It is useful for inspecting summaries and selected traces,
but it does not replace the original run directory.

## Data Handling

Generated `outputs/` directories are ignored by Git. Store large run data in a
separate data repository or archive, and keep credentials only in a local
`.env` file. The tracked `.env.example` documents the supported variables
without containing secrets.

For graph loading instructions, see [Neo4j Export](NEO4J_EXPORT.md).
