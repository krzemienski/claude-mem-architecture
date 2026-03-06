"""CLI entry point for Claude Mem Architecture."""

import argparse
import json
import sys
from pathlib import Path

from .core import ObservationStore, ObservationType, Observation, create_store


def main():
    parser = argparse.ArgumentParser(
        prog="claude-mem",
        description="Cross-session memory observation store",
    )
    parser.add_argument("--db", default="observations.db", help="Database path")
    sub = parser.add_subparsers(dest="command")

    rec = sub.add_parser("record", help="Record an observation")
    rec.add_argument("--session", required=True, help="Session ID")
    rec.add_argument("--type", choices=["discovery", "error", "decision", "pattern"], required=True)
    rec.add_argument("--title", required=True)
    rec.add_argument("--content", required=True)
    rec.add_argument("--context", default="")
    rec.add_argument("--evidence", default="")
    rec.add_argument("--tags", default="", help="Comma-separated tags")

    search = sub.add_parser("search", help="Search observations")
    search.add_argument("query", help="Search query")
    search.add_argument("--limit", type=int, default=10)

    patterns = sub.add_parser("patterns", help="Analyze observation patterns")
    patterns.add_argument("--min-size", type=int, default=3, help="Min cluster size")

    stats = sub.add_parser("stats", help="Show store statistics")

    export = sub.add_parser("export", help="Export observations to JSON")
    export.add_argument("output", help="Output JSON path")

    args = parser.parse_args()
    store = create_store(args.db)

    try:
        if args.command == "record":
            tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
            obs = Observation(
                id=None, session_id=args.session,
                obs_type=ObservationType(args.type),
                title=args.title, content=args.content,
                context=args.context, evidence=args.evidence, tags=tags,
            )
            obs_id = store.record(obs)
            print(f"Recorded observation #{obs_id}")

        elif args.command == "search":
            results = store.search(args.query, limit=args.limit)
            for r in results:
                print(f"  [{r.score:.3f}] #{r.observation.id} {r.observation.title}")
                print(f"          {r.snippet}")

        elif args.command == "patterns":
            clusters = store.analyze_patterns(min_cluster_size=args.min_size)
            for p in clusters:
                print(f"  [{p.observation_count} obs] {p.category}: {p.representative_title}")
                print(f"          Tags: {', '.join(p.common_tags)}, Refs: {p.reference_count}")

        elif args.command == "stats":
            print(f"Total observations: {store.count()}")
            print(f"Sessions: {len(store.session_ids())}")

        elif args.command == "export":
            count = store.export_json(Path(args.output))
            print(f"Exported {count} observations to {args.output}")

        else:
            parser.print_help()
    finally:
        store.close()


if __name__ == "__main__":
    main()
