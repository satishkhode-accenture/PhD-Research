"""Capability Store: SQLite-backed Memory, Knowledge, and Skills storage."""
import sqlite3
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

STORE_TYPES = ("memory", "knowledge", "skill")


class StaleReview(RuntimeError):
    """The skill changed after the reviewer looked at it (its version moved on)."""


@dataclass
class CapabilityEntry:
    id: Optional[int]
    store_type: str          # "memory" | "knowledge" | "skill"
    content: str
    source_experience_ids: List[int]
    utility_score: float
    confidence: float
    version: int
    created_at: float
    updated_at: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    approved: bool = False   # Skills require explicit approval


class CapabilityStore:
    """Persistent store for Memory, Knowledge, and Skills."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._init_schema()

    def close(self):
        with self._lock:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def _check_type(store_type: str):
        if store_type not in STORE_TYPES:
            raise ValueError(f"store_type must be one of {STORE_TYPES}, got {store_type!r}")

    @staticmethod
    def _cap_row(r) -> Dict:
        d = dict(r)
        d["source_exp_ids"] = json.loads(d["source_exp_ids"])
        d["metadata"] = json.loads(d["metadata"])
        d["approved"] = bool(d["approved"])
        return d

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiences (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                task        TEXT NOT NULL,
                action      TEXT NOT NULL,
                outcome     TEXT NOT NULL,
                reward      REAL NOT NULL,
                utility_class TEXT,
                created_at  REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS capabilities (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                store_type      TEXT NOT NULL CHECK(store_type IN ('memory','knowledge','skill')),
                content         TEXT NOT NULL,
                source_exp_ids  TEXT NOT NULL,   -- JSON list
                utility_score   REAL NOT NULL,
                confidence      REAL NOT NULL,
                version         INTEGER NOT NULL DEFAULT 1,
                created_at      REAL NOT NULL,
                updated_at      REAL NOT NULL,
                metadata        TEXT NOT NULL DEFAULT '{}',
                approved        INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS evolution_log (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id    INTEGER,
                decision        TEXT NOT NULL,  -- ACCEPT | REJECT
                lcb_delta_u     REAL,
                ucb_f           REAL,
                ucb_r           REAL,
                ucb_c           REAL,
                reason          TEXT,
                created_at      REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL      -- JSON
            );

            CREATE INDEX IF NOT EXISTS idx_cap_type ON capabilities(store_type, approved);
            CREATE INDEX IF NOT EXISTS idx_exp_created ON experiences(created_at);
            CREATE INDEX IF NOT EXISTS idx_exp_class ON experiences(utility_class);
            CREATE INDEX IF NOT EXISTS idx_evo_candidate ON evolution_log(candidate_id);
        """)
        self._conn.commit()

    # -- Experience ----------------------------------------------------------

    def store_experience(self, task: str, action: str, outcome: str,
                         reward: float, utility_class: str = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO experiences (task, action, outcome, reward, utility_class, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (task, action, outcome, reward, utility_class, time.time())
            )
            self._conn.commit()
            return cur.lastrowid

    def get_experiences(self, limit: int = 50,
                        utility_class: str = None) -> List[Dict]:
        q = "SELECT * FROM experiences"
        params: list = []
        if utility_class:
            q += " WHERE utility_class=?"
            params.append(utility_class)
        q += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    # -- Capabilities --------------------------------------------------------

    def store_capability(self, store_type: str, content: str,
                         source_exp_ids: List[int], utility_score: float,
                         confidence: float, metadata: Dict = None,
                         approved: bool = False) -> int:
        self._check_type(store_type)
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO capabilities "
                "(store_type, content, source_exp_ids, utility_score, confidence, "
                " version, created_at, updated_at, metadata, approved) "
                "VALUES (?,?,?,?,?,1,?,?,?,?)",
                (store_type, content, json.dumps(source_exp_ids),
                 utility_score, confidence, now, now,
                 json.dumps(metadata or {}), int(approved))
            )
            self._conn.commit()
            return cur.lastrowid

    def get_capability(self, capability_id: int) -> Optional[Dict]:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM capabilities WHERE id=?", (capability_id,)
            ).fetchone()
        return self._cap_row(r) if r else None

    def get_capabilities(self, store_type: str = None,
                         approved_only: bool = False) -> List[Dict]:
        q = "SELECT * FROM capabilities WHERE 1=1"
        params = []
        if store_type:
            self._check_type(store_type)
            q += " AND store_type=?"
            params.append(store_type)
        if approved_only:
            q += " AND approved=1"
        q += " ORDER BY updated_at DESC, id DESC"
        with self._lock:
            rows = self._conn.execute(q, params).fetchall()
        return [self._cap_row(r) for r in rows]

    def get_active_capabilities(self, store_type: str = None) -> List[Dict]:
        """Capabilities an agent may USE: everything except skills that have not
        been approved by a human. Use this, not `get_capabilities`, to build an
        agent's context."""
        return [c for c in self.get_capabilities(store_type)
                if c["store_type"] != "skill" or c["approved"]]

    def get_pending_skills(self) -> List[Dict]:
        """Skills waiting for a human decision (new, or edited since approval).
        Skills a reviewer rejected are not listed again."""
        return [c for c in self.get_capabilities("skill")
                if not c["approved"] and c["metadata"].get("approval_status") != "rejected"]

    def review_capability(self, capability_id: int, approve: bool, reviewer: str,
                          note: str = "", expected_version: int = None) -> Dict:
        """Record a human decision on a skill, with an audit trail in its metadata
        (`approval_status`, `approval_history`). `expected_version` should be the
        version the reviewer was shown: if the skill has changed since, the
        review is refused (StaleReview) rather than approving unseen content.
        Rejecting an approved skill revokes it. Returns the updated capability."""
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("a review needs a named reviewer")
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                raise KeyError(f"capability {capability_id} not found")
            if cur["store_type"] != "skill":
                raise ValueError("only skills go through human review "
                                 f"(capability {capability_id} is {cur['store_type']!r})")
            if expected_version is not None and expected_version != cur["version"]:
                raise StaleReview(
                    f"skill {capability_id} is at version {cur['version']}, but the "
                    f"review was for version {expected_version}; read it again")
            history = list(cur["metadata"].get("approval_history", []))
            history.append({"action": "approve" if approve else "reject",
                            "reviewer": reviewer.strip(), "note": note,
                            "version": cur["version"], "at": time.time()})
            meta = {**cur["metadata"], "approval_history": history,
                    "approval_status": "approved" if approve else "rejected"}
            self._conn.execute(
                "UPDATE capabilities SET approved=?, metadata=?, updated_at=? WHERE id=?",
                (int(approve), json.dumps(meta), time.time(), capability_id))
            self._conn.commit()
            return self.get_capability(capability_id)

    def update_capability(self, capability_id: int, content: str = None,
                          utility_score: float = None, confidence: float = None,
                          metadata: Dict = None) -> int:
        """Update fields and bump version. Returns the new version.

        Metadata is merged into the existing metadata. Editing content resets
        approval for skills so a changed skill must be re-approved.
        """
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                raise KeyError(f"capability {capability_id} not found")
            new_content = cur["content"] if content is None else content
            new_meta = {**cur["metadata"], **(metadata or {})}
            approved = cur["approved"]
            if content is not None and content != cur["content"] and cur["store_type"] == "skill":
                approved = False
                new_meta["approval_status"] = "pending"      # changed content: review again
            version = cur["version"] + 1
            self._conn.execute(
                "UPDATE capabilities SET content=?, utility_score=?, confidence=?, "
                "metadata=?, approved=?, version=?, updated_at=? WHERE id=?",
                (new_content,
                 cur["utility_score"] if utility_score is None else utility_score,
                 cur["confidence"] if confidence is None else confidence,
                 json.dumps(new_meta), int(approved), version, time.time(),
                 capability_id)
            )
            self._conn.commit()
            return version

    def delete_capability(self, capability_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM capabilities WHERE id=?", (capability_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def approve_capability(self, capability_id: int):
        self._set_approved(capability_id, True)

    def revoke_approval(self, capability_id: int):
        self._set_approved(capability_id, False)

    def _set_approved(self, capability_id: int, value: bool):
        with self._lock:
            cur = self._conn.execute(
                "UPDATE capabilities SET approved=?, updated_at=? WHERE id=?",
                (int(value), time.time(), capability_id)
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"capability {capability_id} not found")

    # -- Evolution log -------------------------------------------------------

    def log_evolution(self, candidate_id: int, decision: str,
                      lcb_delta_u: float, ucb_f: float, ucb_r: float,
                      ucb_c: float, reason: str):
        with self._lock:
            self._conn.execute(
                "INSERT INTO evolution_log "
                "(candidate_id, decision, lcb_delta_u, ucb_f, ucb_r, ucb_c, reason, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (candidate_id, decision, lcb_delta_u, ucb_f, ucb_r, ucb_c,
                 reason, time.time())
            )
            self._conn.commit()

    def get_evolution_log(self) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evolution_log ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- Metadata (small JSON key/value state, e.g. the alpha budget) ----------

    def set_meta(self, key: str, value: Any):
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)))
            self._conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock:
            r = self._conn.execute(
                "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def summary(self) -> Dict[str, int]:
        with self._lock:
            counts = {
                t: self._conn.execute(
                    "SELECT COUNT(*) FROM capabilities WHERE store_type=?", (t,)
                ).fetchone()[0]
                for t in STORE_TYPES
            }
            counts["experiences"] = self._conn.execute(
                "SELECT COUNT(*) FROM experiences").fetchone()[0]
            counts["evolutions"] = self._conn.execute(
                "SELECT COUNT(*) FROM evolution_log").fetchone()[0]
        return counts
