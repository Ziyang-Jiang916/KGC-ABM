# Neo4j Export

Export a checkpoint into a Neo4j-compatible directory:

```powershell
python -m kgc_abm.cli export-neo4j `
  --checkpoint <checkpoint> `
  --out <directory>
```

## Generated Files

| File | Purpose |
|---|---|
| `nodes.csv` | Node identifiers, labels, and serialized properties |
| `relationships.csv` | Typed relationships, scope metadata, and serialized properties |
| `import_graph.cypher` | CSV-based import script |
| `graph.cypher` | Direct Cypher statements for smaller graph snapshots |
| `graph_stats.json` | Node, relationship, and schema counts |
| `graph_audit.json` | Machine-readable structural checks |
| `graph_audit.csv` | Tabular form of the structural checks |
| `README.md` | Manifest generated with the export |

## Import Options

For the CSV path, place `nodes.csv` and `relationships.csv` in the Neo4j import
directory, then run `import_graph.cypher` in Neo4j Browser or Cypher Shell. The
script uses `apoc.create.relationship`, so the APOC plugin must be available.

For a compact snapshot, run `graph.cypher` directly. Review `graph_audit.json`
before loading when the export is being used for downstream analysis.

The CSV import exposes `scope` and `owner_agent_id` as relationship columns and
keeps additional visibility metadata in `properties_json`. The direct Cypher
export writes each relationship's original properties. Scope values distinguish
shared world state, owner-private cognition, participant-private communication,
and bounded coordination or task context.
