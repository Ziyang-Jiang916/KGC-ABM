# Graph Schema

KGC-ABM uses a typed property graph to represent the simulated world together
with agent-specific perspectives. Nodes and relationships have stable string
identifiers and may carry additional JSON-compatible properties.

## Node Families

| Family | Representative labels | Purpose |
|---|---|---|
| Actors and groups | `Agent`, `Household`, `Organization` | Participants and social structure |
| Spatial system | `Place`, `Facility`, `Route`, `Resource` | Locations, mobility, and shared resources |
| Plans and duties | `Task`, `Obligation`, `Responsibility`, `PlanSnapshot`, `Habit` | Scheduled activity and responsibility state |
| Events and information | `Event`, `InformationItem`, `KnowledgeClaim` | External changes and claims about the world |
| Communication and coordination | `CommunicationChannel`, `MessageEpisode`, `CoordinationEpisode`, `HandoffEpisode` | Interaction history and responsibility transfer |
| Beliefs and experience | `RouteReliabilityBelief`, `AgentAvailabilityBelief`, `SourceReliabilityProfile`, `Reflection` | Agent-specific interpretation and learned state |
| Provenance | `DecisionEpisode`, `GraphDelta`, `ArchivedMemory` | Runtime provenance and graph evolution |

## Relationship Families

| Family | Representative types |
|---|---|
| Membership and social structure | `MEMBER_OF`, `LIVES_WITH`, `PARENT_OF`, `PARTNER_OF`, `WORKS_AT` |
| Location and routing | `LOCATED_AT`, `CONNECTS_FROM`, `CONNECTS_TO`, `REQUIRES_ROUTE`, `AFFECTS` |
| Tasks and responsibility | `ASSIGNED_TO`, `RESPONSIBLE_FOR`, `BACKUP_FOR`, `OWNS_TASK`, `PART_OF_PLAN` |
| Information and belief | `ASSERTS`, `SUPPORTS`, `CONTRADICTS`, `CORRECTS`, `BELIEVES`, `DOUBTS`, `AWARE_OF` |
| Communication and coordination | `CONTAINS_CLAIM`, `REPOSTS`, `COMMENTS_ON`, `INITIATES`, `TARGETS`, `RESULTS_IN` |
| Provenance and revision | `DERIVED_FROM`, `USES_IN_DECISION`, `REFLECTS_ON`, `SUPERSEDED_BY`, `ARCHIVED_AS` |

Core labels and relationship types are listed in `src/kgc_abm/model/enums.py`.
Scenario and workflow modules may add typed extensions while preserving the
same property-graph representation.

## World State and Agent Perspectives

Relationships carry visibility metadata that distinguishes shared world state,
owner-private cognition, participant-private communication, and bounded
coordination or task context. Common fields include `scope`,
`visibility_scope`, `owner_agent_id`, and participant identifiers.

The policy implementation in `src/kgc_abm/graph/visibility.py` controls which
objects may enter an agent-specific graph view. Graph exports retain the
relationship scope and owner, while the serialized properties preserve
additional visibility metadata. See [Neo4j Export](NEO4J_EXPORT.md) for the
export format.
