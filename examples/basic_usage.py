#!/usr/bin/env python3
"""Basic usage of claude-mem-architecture.

Demonstrates the cross-session memory system:
1. Record observations with typed metadata
2. Search using TF-IDF cosine similarity
3. Analyze patterns across observations
4. Export and import observation data
"""

from pathlib import Path
from claude_mem_architecture.core import (
    Observation,
    ObservationStore,
    ObservationType,
)


def main() -> None:
    # --- 1. Create or open a store ---
    store = ObservationStore(db_path=Path("memory.db"))
    print(f"Opened store: {store.count()} existing observations\n")

    # --- 2. Record observations from development sessions ---
    print("=== Recording Observations ===\n")

    store.record(Observation(
        obs_type=ObservationType.DECISION,
        content="Chose SQLite over PostgreSQL for the observation store because "
                "it requires zero configuration and the data is local to each developer.",
        tags=["architecture", "database", "sqlite"],
        session_id="session-001",
        project="claude-mem",
    ))

    store.record(Observation(
        obs_type=ObservationType.DISCOVERY,
        content="TF-IDF cosine similarity with Python stdlib only achieves 85% recall "
                "compared to sklearn, but avoids a heavy dependency for simple search.",
        tags=["search", "tfidf", "performance"],
        session_id="session-001",
        project="claude-mem",
    ))

    store.record(Observation(
        obs_type=ObservationType.BUG_FIX,
        content="Fixed a bug where observation timestamps used local time instead of UTC, "
                "causing cross-timezone session correlation to fail silently.",
        tags=["bug", "timezone", "utc"],
        session_id="session-002",
        project="claude-mem",
    ))

    store.record(Observation(
        obs_type=ObservationType.DECISION,
        content="Switched from JSON file storage to append-only SQLite WAL mode. "
                "Write throughput improved 12x and concurrent reads no longer block.",
        tags=["architecture", "database", "sqlite", "performance"],
        session_id="session-003",
        project="claude-mem",
    ))

    store.record(Observation(
        obs_type=ObservationType.DISCOVERY,
        content="Pattern analysis reveals that sessions with more than 5 Grep calls "
                "before the first Edit have a 73% higher success rate.",
        tags=["analytics", "patterns", "grep", "success-rate"],
        session_id="session-004",
        project="claude-mem",
    ))

    store.record(Observation(
        obs_type=ObservationType.LEARNING,
        content="Append-only stores work well for observation data because observations "
                "are immutable facts. No need for UPDATE or DELETE operations.",
        tags=["architecture", "append-only", "immutable"],
        session_id="session-004",
        project="claude-mem",
    ))

    print(f"Total observations: {store.count()}\n")

    # --- 3. Semantic search ---
    print("=== Semantic Search ===\n")

    results = store.search("database architecture decision", limit=3)
    print("Query: 'database architecture decision'")
    for obs, score in results:
        print(f"  [{score:.3f}] ({obs.obs_type.value}) {obs.content[:80]}...")
    print()

    results = store.search("performance improvement", limit=3)
    print("Query: 'performance improvement'")
    for obs, score in results:
        print(f"  [{score:.3f}] ({obs.obs_type.value}) {obs.content[:80]}...")
    print()

    # --- 4. Filter by type ---
    print("=== Filter by Type ===\n")
    decisions = store.by_type(ObservationType.DECISION)
    print(f"Decisions: {len(decisions)}")
    for obs in decisions:
        print(f"  - {obs.content[:70]}...")
    print()

    # --- 5. Analyze patterns ---
    print("=== Pattern Analysis ===\n")
    patterns = store.analyze_patterns()
    print(f"Top tags:")
    for tag, count in patterns["top_tags"][:5]:
        print(f"  {tag}: {count}")
    print(f"\nType distribution:")
    for obs_type, count in patterns["type_distribution"].items():
        print(f"  {obs_type}: {count}")
    print(f"\nSessions: {patterns['session_count']}")
    print(f"Projects: {patterns['project_count']}")

    # --- 6. Export ---
    print("\n=== Export ===\n")
    export_path = Path("observations_export.json")
    store.export_json(export_path)
    print(f"Exported to {export_path}")

    store.close()


if __name__ == "__main__":
    main()
