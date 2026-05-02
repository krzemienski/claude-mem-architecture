# Claude Mem Architecture

> Python + SQLite observation store — cross-session memory for Claude Code agents.

Live site: [withagents.dev/posts/post-12-claude-mem](https://withagents.dev/posts/post-12-claude-mem)
Field journal entry: [withagents.dev/posts/post-12-claude-mem](https://withagents.dev/posts/post-12-claude-mem)

---


> Building a cross-session memory architecture that turns individual Claude sessions into cumulative organizational knowledge.

Claude Code sessions are stateless by design. Across 14,391 sessions, that statelessness becomes expensive -- the same bugs, patterns, and wrong approaches recur. claude-mem is an append-only observation store with semantic vector search that lets new sessions query what past sessions learned. Sessions with memory access resolve issues 3.2x faster, and a pattern analyzer has identified 23 recurring mistake categories.

## Architecture

```mermaid
graph TD
    S1[Session 1] -->|observe| DB[(Observation Store<br/>SQLite + Vector Index)]
    S2[Session 2] -->|observe| DB
    S3[Session N] -->|observe| DB
    DB -->|semantic search| Q[Query Engine]
    Q -->|precedents| S4[New Session]
    DB -->|aggregate| P[Pattern Analyzer]
    P -->|insights| D[Dashboard]
```

## Quick Start

```bash
pip install -e .
claude-mem init --db memory.db
claude-mem search "WebSocket reconnection timeout"
```

## Usage

```python
from claude_mem_architecture.core import ObservationStore

store = ObservationStore("memory.db")

# Record an observation
store.record_observation(
    session_id="session-1423",
    obs_type="discovery",
    content="WebSocket reconnection requires exponential backoff. "
            "3 sessions failed with linear retry, exponential solved in session #4.",
    tags=["websocket", "ios", "networking"],
)

# Search for relevant precedents
results = store.search("connection drops after 30 seconds", limit=5)
for obs in results:
    print(f"[{obs.obs_type}] {obs.content} (similarity: {obs.similarity:.2f})")

# Analyze patterns across the corpus
patterns = store.analyze_patterns(min_cluster_size=5)
for pattern in patterns:
    print(f"Category: {pattern.name} ({pattern.observation_count} observations)")
```

## Key Numbers

| Metric | Value |
|--------|-------|
| Total observations | 14,391 |
| Recurring mistake categories | 23 |
| Resolution speedup with memory | 3.2x |
| Search latency at scale | <50ms |
| Semantic similarity threshold | 0.7 |
| Precedent coverage at 14K obs | 73% |

## From the Blog

This is the companion repo for [Agentic Development #15: 14,391 Sessions Taught My AI to Remember](https://agenticdevelopment.com/posts/post-15-cross-session-memory).

## License

MIT
