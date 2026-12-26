# Neo4j import example

After running a scenario or exporting a checkpoint:

```bash
python -m kgc_abm.cli export-neo4j \
  --checkpoint outputs/debug_mock_0600_2300/checkpoints/checkpoint_final.json \
  --out outputs/debug_mock_0600_2300/exports/final_neo4j
```

The export directory contains:

- `nodes.csv`
- `relationships.csv`
- `import_graph.cypher`
- `graph.cypher`
- `graph_stats.json`
- `graph_audit.json`
- `graph_audit.csv`

Use `graph_audit.json` first to review isolated nodes, `DecisionEpisode` records
without graph evidence, tasks missing assignees or route links, failed tasks
without reasons, reflections without targets, and structural warnings.
