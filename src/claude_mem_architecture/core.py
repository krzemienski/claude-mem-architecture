"""
Claude Mem Architecture — SQLite observation store with cross-session memory search.

An append-only observation store that captures discoveries, errors, decisions, and
patterns from AI coding sessions. Supports semantic search via TF-IDF vector
similarity to surface relevant precedents for new sessions.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional


class ObservationType(Enum):
    DISCOVERY = "discovery"
    ERROR = "error"
    DECISION = "decision"
    PATTERN = "pattern"


@dataclass(frozen=True)
class Observation:
    """A structured record capturing something worth remembering."""
    id: Optional[int]
    session_id: str
    obs_type: ObservationType
    title: str
    content: str
    context: str = ""
    evidence: str = ""
    tags: tuple[str, ...] = ()
    created_at: str = ""
    referenced_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    """A search result with relevance score."""
    observation: Observation
    score: float
    snippet: str = ""


@dataclass(frozen=True)
class PatternCluster:
    """A cluster of semantically related observations."""
    category: str
    observation_count: int
    representative_title: str
    common_tags: list[str]
    reference_count: int


# ---------- TF-IDF text similarity (no external deps) ----------

_STOP_WORDS = frozenset(
    "a an the is was were be been being have has had do does did will would "
    "shall should may might can could and but or nor for yet so at by to from "
    "in on of with as it its this that these those i me my we our you your he "
    "him his she her they them their".split()
)


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in _STOP_WORDS and len(w) > 1]


def _term_frequency(tokens: list[str]) -> dict[str, float]:
    counts = Counter(tokens)
    total = len(tokens) if tokens else 1
    return {t: c / total for t, c in counts.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ---------- SQLite observation store ----------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    obs_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    context TEXT DEFAULT '',
    evidence TEXT DEFAULT '',
    tags TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    tokens TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS references (
    observer_id INTEGER NOT NULL,
    referenced_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (observer_id, referenced_id),
    FOREIGN KEY (observer_id) REFERENCES observations(id),
    FOREIGN KEY (referenced_id) REFERENCES observations(id)
);

CREATE INDEX IF NOT EXISTS idx_obs_session ON observations(session_id);
CREATE INDEX IF NOT EXISTS idx_obs_type ON observations(obs_type);
CREATE INDEX IF NOT EXISTS idx_obs_created ON observations(created_at);
"""


class ObservationStore:
    """Append-only SQLite store for cross-session observations."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def record(self, observation: Observation) -> int:
        """Append an observation. Returns the new observation ID."""
        tokens = json.dumps(_tokenize(f"{observation.title} {observation.content} {observation.context}"))
        tags_json = json.dumps(list(observation.tags))
        created = observation.created_at or datetime.now(timezone.utc).isoformat()

        cursor = self._conn.execute(
            """INSERT INTO observations (session_id, obs_type, title, content, context, evidence, tags, created_at, tokens)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (observation.session_id, observation.obs_type.value, observation.title,
             observation.content, observation.context, observation.evidence,
             tags_json, created, tokens),
        )
        self._conn.commit()
        return cursor.lastrowid or 0

    def add_reference(self, observer_id: int, referenced_id: int) -> None:
        """Record that one observation references another."""
        now = datetime.now(timezone.utc).isoformat()
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO references (observer_id, referenced_id, created_at) VALUES (?, ?, ?)",
                (observer_id, referenced_id, now),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            pass

    def get(self, obs_id: int) -> Optional[Observation]:
        """Retrieve a single observation by ID."""
        row = self._conn.execute("SELECT * FROM observations WHERE id = ?", (obs_id,)).fetchone()
        if not row:
            return None
        return self._row_to_observation(row)

    def search(self, query: str, limit: int = 10, threshold: float = 0.1) -> list[SearchResult]:
        """Semantic search using TF-IDF cosine similarity."""
        query_tokens = _tokenize(query)
        query_tf = _term_frequency(query_tokens)
        if not query_tf:
            return []

        rows = self._conn.execute(
            "SELECT id, title, content, context, tokens FROM observations"
        ).fetchall()

        # Build IDF from corpus
        doc_count = len(rows) if rows else 1
        term_doc_freq: Counter[str] = Counter()
        doc_tfs: list[tuple[int, str, str, str, dict[str, float]]] = []
        for row_id, title, content, context, tokens_json in rows:
            try:
                tokens = json.loads(tokens_json) if tokens_json else _tokenize(f"{title} {content} {context}")
            except json.JSONDecodeError:
                tokens = _tokenize(f"{title} {content} {context}")
            tf = _term_frequency(tokens)
            term_doc_freq.update(tf.keys())
            doc_tfs.append((row_id, title, content, context, tf))

        idf = {
            term: math.log(doc_count / (1 + freq))
            for term, freq in term_doc_freq.items()
        }

        query_tfidf = {t: tf * idf.get(t, 0) for t, tf in query_tf.items()}
        scored: list[tuple[float, int]] = []
        for row_id, title, content, context, tf in doc_tfs:
            doc_tfidf = {t: tf_val * idf.get(t, 0) for t, tf_val in tf.items()}
            sim = _cosine_similarity(query_tfidf, doc_tfidf)
            if sim >= threshold:
                scored.append((sim, row_id))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, obs_id in scored[:limit]:
            obs = self.get(obs_id)
            if obs:
                snippet = obs.content[:200] + "..." if len(obs.content) > 200 else obs.content
                results.append(SearchResult(observation=obs, score=round(score, 4), snippet=snippet))
        return results

    def search_by_tags(self, tags: list[str], limit: int = 20) -> list[Observation]:
        """Find observations matching any of the given tags."""
        rows = self._conn.execute("SELECT * FROM observations ORDER BY created_at DESC").fetchall()
        results = []
        tag_set = set(t.lower() for t in tags)
        for row in rows:
            obs = self._row_to_observation(row)
            if tag_set & set(t.lower() for t in obs.tags):
                results.append(obs)
                if len(results) >= limit:
                    break
        return results

    def count(self) -> int:
        """Return total observation count."""
        row = self._conn.execute("SELECT COUNT(*) FROM observations").fetchone()
        return row[0] if row else 0

    def session_ids(self) -> list[str]:
        """List all unique session IDs."""
        rows = self._conn.execute("SELECT DISTINCT session_id FROM observations ORDER BY session_id").fetchall()
        return [r[0] for r in rows]

    def analyze_patterns(self, min_cluster_size: int = 3) -> list[PatternCluster]:
        """Group observations by semantic similarity and extract patterns."""
        rows = self._conn.execute(
            "SELECT id, title, content, tags, obs_type FROM observations"
        ).fetchall()
        if not rows:
            return []

        # Simple tag-based clustering
        tag_clusters: dict[str, list[tuple[int, str, list[str]]]] = {}
        for row_id, title, content, tags_json, obs_type in rows:
            try:
                tags = json.loads(tags_json) if tags_json else []
            except json.JSONDecodeError:
                tags = []
            for tag in tags:
                tag_lower = tag.lower()
                tag_clusters.setdefault(tag_lower, []).append((row_id, title, tags))

        # Count references per cluster
        ref_rows = self._conn.execute("SELECT referenced_id FROM references").fetchall()
        ref_counts = Counter(r[0] for r in ref_rows)

        patterns = []
        for tag, members in tag_clusters.items():
            if len(members) < min_cluster_size:
                continue
            all_tags: Counter[str] = Counter()
            total_refs = 0
            for obs_id, _, tags in members:
                for t in tags:
                    all_tags[t.lower()] += 1
                total_refs += ref_counts.get(obs_id, 0)
            patterns.append(PatternCluster(
                category=tag,
                observation_count=len(members),
                representative_title=members[0][1],
                common_tags=[t for t, _ in all_tags.most_common(5)],
                reference_count=total_refs,
            ))

        patterns.sort(key=lambda p: p.observation_count, reverse=True)
        return patterns

    def export_json(self, output_path: Path) -> int:
        """Export all observations to a JSON file. Returns count."""
        rows = self._conn.execute("SELECT * FROM observations ORDER BY id").fetchall()
        observations = [self._row_to_observation(r) for r in rows]
        data = [{
            "id": o.id, "session_id": o.session_id, "type": o.obs_type.value,
            "title": o.title, "content": o.content, "context": o.context,
            "evidence": o.evidence, "tags": list(o.tags), "created_at": o.created_at,
        } for o in observations]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, indent=2))
        return len(data)

    def _row_to_observation(self, row: tuple) -> Observation:
        try:
            tags = tuple(json.loads(row[7])) if row[7] else ()
        except (json.JSONDecodeError, IndexError):
            tags = ()

        refs_rows = self._conn.execute(
            "SELECT observer_id FROM references WHERE referenced_id = ?", (row[0],)
        ).fetchall()

        return Observation(
            id=row[0],
            session_id=row[1],
            obs_type=ObservationType(row[2]),
            title=row[3],
            content=row[4],
            context=row[5],
            evidence=row[6],
            tags=tags,
            created_at=row[8],
            referenced_by=tuple(r[0] for r in refs_rows),
        )


def create_store(db_path: str | Path = "observations.db") -> ObservationStore:
    """Create or open an observation store."""
    return ObservationStore(Path(db_path))
