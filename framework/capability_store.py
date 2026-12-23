"""Capability Store: SQLite-backed Memory, Knowledge, and Skills storage."""
import hashlib
import hmac
import os
import sqlite3
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


_clock_lock = threading.Lock()
_last_stamp = 0.0


def _now() -> float:
    """Wall-clock time that never repeats within this process. On Windows (before
    Python 3.13) `time.time()` ticks only every ~15 ms, so two writes in a row can get the
    same stamp and "most recently updated first" would depend on the clock's resolution."""
    global _last_stamp
    with _clock_lock:
        t = time.time()
        if t <= _last_stamp:
            t = _last_stamp + 1e-6
        _last_stamp = t
        return t

STORE_TYPES = ("memory", "knowledge", "skill")


AUTO_REVIEWER = "auto"            # reserved: approvals made by the pipeline itself


class RecheckRequired(ValueError):
    """Approval needs a passing, current re-check of the skill."""


class ReviewerNotAllowed(ValueError):
    """The reviewer is not on the store's allow-list."""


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

    def __init__(self, db_path: str = ":memory:", approval_key=None, timeout: float = 60.0):
        """`approval_key` (bytes or str; default: env CAPSTORE_APPROVAL_KEY) makes
        skill approvals tamper-evident - see "Human review of skills" below.
        `timeout`: seconds to wait for another process's write lock before raising
        "database is locked" (SQLite's default of 5 s is too short when many runs
        share one file)."""
        key = approval_key if approval_key is not None else os.environ.get("CAPSTORE_APPROVAL_KEY")
        self._key = key.encode("utf-8") if isinstance(key, str) else (key or None)
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=timeout)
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

            CREATE TABLE IF NOT EXISTS capability_versions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                capability_id   INTEGER NOT NULL,
                version         INTEGER NOT NULL,
                content         TEXT NOT NULL,
                utility_score   REAL NOT NULL,
                confidence      REAL NOT NULL,
                approved        INTEGER NOT NULL,
                metadata        TEXT NOT NULL DEFAULT '{}',
                reason          TEXT NOT NULL,
                created_at      REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS capability_observations (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                capability_id   INTEGER NOT NULL,
                version         INTEGER NOT NULL,
                success         INTEGER NOT NULL,
                violation       INTEGER NOT NULL DEFAULT 0,
                task_id         TEXT,
                created_at      REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS monitor_alarms (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                capability_id   INTEGER NOT NULL,
                version         INTEGER NOT NULL,
                kind            TEXT NOT NULL,
                detail          TEXT NOT NULL DEFAULT '{}',   -- JSON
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
            CREATE INDEX IF NOT EXISTS idx_ver_cap ON capability_versions(capability_id, version);
            CREATE INDEX IF NOT EXISTS idx_obs_cap ON capability_observations(capability_id, version);
            CREATE INDEX IF NOT EXISTS idx_alarm_cap ON monitor_alarms(capability_id, version);
        """)
        self._conn.commit()

    # -- Experience ----------------------------------------------------------

    def store_experience(self, task: str, action: str, outcome: str,
                         reward: float, utility_class: str = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO experiences (task, action, outcome, reward, utility_class, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (task, action, outcome, reward, utility_class, _now())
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
        if store_type == "skill" and approved and not (metadata or {}).get("approval_history"):
            raise ValueError("an approved skill needs an approval record: store it pending "
                             "and use review_capability (or system_approve)")
        now = _now()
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
            cap_id = cur.lastrowid
        self._snapshot(cap_id, "created")
        return cap_id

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
        return [c for c in self.get_capabilities(store_type) if self._valid_approval(c)]

    def get_pending_skills(self) -> List[Dict]:
        """Skills waiting for a human decision (new, or edited since approval).
        Skills a reviewer rejected are not listed again."""
        return [c for c in self.get_capabilities("skill")
                if not c["approved"] and c["metadata"].get("approval_status") != "rejected"]

    # -- Human review of skills ---------------------------------------------------
    #
    # A skill is USABLE only if approved. With an approval key (constructor argument
    # or CAPSTORE_APPROVAL_KEY) every approval is HMAC-signed over the skill id,
    # its content hash, the action and the reviewer, and a skill whose approval
    # does not verify is not usable: flipping `approved` in the database file
    # without the key does nothing. Without a key, approvals are recorded but are
    # labels, not proof.

    @staticmethod
    def _sha(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _sign(self, capability_id: int, content: str, action: str, reviewer: str) -> str:
        msg = f"{capability_id}|{self._sha(content)}|{action}|{reviewer}".encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def _valid_approval(self, cap: Dict, strict: bool = False) -> bool:
        """True if this capability may be used. Non-skills always may. A skill
        needs approved=1 and, when a key is set (or `strict`), an approval record
        for its current content, signed if there is a key."""
        if cap["store_type"] != "skill":
            return True
        if not cap["approved"]:
            return False
        if self._key is None and not strict:
            return True
        hist = cap["metadata"].get("approval_history") or []
        if not hist or hist[-1].get("action") != "approve":
            return False
        last = hist[-1]
        if last.get("content_sha256") != self._sha(cap["content"]):
            return False
        if self._key is None:
            return True
        sig = last.get("signature")
        return bool(sig) and hmac.compare_digest(
            sig, self._sign(cap["id"], cap["content"], "approve", last.get("reviewer", "")))

    @staticmethod
    def _check_reserved(metadata):
        bad = set(metadata or {}) & {"approval_history", "approval_status", "rollback_history"}
        if bad:
            raise ValueError(f"{sorted(bad)} can only be changed through review_capability")

    def verify_approvals(self) -> List[int]:
        """Ids of skills marked approved whose approval record is missing, for
        different content, or (with a key) not validly signed - i.e. approved
        outside `review_capability`. They are not usable."""
        return sorted(c["id"] for c in self.get_capabilities("skill")
                      if c["approved"] and not self._valid_approval(c, strict=True))

    def set_reviewers(self, names: Optional[List[str]]):
        """Only these names may review skills (None removes the restriction)."""
        if names is not None:
            names = sorted({n.strip() for n in names if isinstance(n, str) and n.strip()})
            if any(n.lower() == AUTO_REVIEWER for n in names):
                raise ValueError(f"{AUTO_REVIEWER!r} is reserved")
        self.set_meta("reviewers", names)

    def get_reviewers(self) -> Optional[List[str]]:
        return self.get_meta("reviewers")

    def annotate_capability(self, capability_id: int, metadata: Dict):
        """Merge metadata WITHOUT bumping the version or touching approval (for
        evidence such as a re-check result)."""
        self._check_reserved(metadata)
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                raise KeyError(f"capability {capability_id} not found")
            self._conn.execute("UPDATE capabilities SET metadata=? WHERE id=?",
                               (json.dumps({**cur["metadata"], **metadata}), capability_id))
            self._conn.commit()

    def baseline_fingerprint(self) -> List[List[int]]:
        """(id, version) of every usable capability: what an agent would see now."""
        return sorted([c["id"], c["version"]] for c in self.get_active_capabilities())

    def review_capability(self, capability_id: int, approve: bool, reviewer: str,
                          note: str = "", expected_version: int = None,
                          require_recheck: bool = False) -> Dict:
        """Record a human decision on a skill, with an audit trail in its metadata
        (`approval_status`, `approval_history`).

        * `reviewer` must be a non-empty name, not the reserved "auto", and on the
          allow-list if one is set (`set_reviewers`).
        * `expected_version`: the version the reviewer was shown; if the skill has
          changed since, StaleReview is raised instead of approving unseen content.
        * `require_recheck` (approvals only): the skill must have a PASSING
          re-check (`approval.recheck_skill`) of its current content against the
          capabilities usable now; otherwise RecheckRequired.
        Rejecting an approved skill revokes it. Returns the updated capability."""
        return self._review(capability_id, approve, reviewer, note, expected_version,
                            require_recheck, system=False)

    def system_approve(self, capability_id: int, note: str = "skill_approval=auto") -> Dict:
        """Approval by the pipeline itself (the gate's `skill_approval="auto"`),
        recorded as reviewer "auto" and signed like any other."""
        return self._review(capability_id, True, AUTO_REVIEWER, note, None, False, system=True)

    def _review(self, capability_id, approve, reviewer, note, expected_version,
                require_recheck, system):
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("a review needs a named reviewer")
        reviewer = reviewer.strip()
        if not system:
            if reviewer.lower() == AUTO_REVIEWER:
                raise ValueError(f"{AUTO_REVIEWER!r} is reserved for the pipeline")
            allowed = self.get_reviewers()
            if allowed is not None and reviewer not in allowed:
                raise ReviewerNotAllowed(f"{reviewer!r} is not an authorised reviewer")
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
            if approve and require_recheck:
                rc = cur["metadata"].get("recheck")
                if not rc or not rc.get("passed") or rc.get("content_sha256") != self._sha(cur["content"]):
                    raise RecheckRequired(
                        f"skill {capability_id} has no passing re-check of its current content")
                if rc.get("baseline") != self.baseline_fingerprint():
                    raise RecheckRequired(
                        f"the store changed since skill {capability_id} was re-checked; re-check again")
            action = "approve" if approve else "reject"
            entry = {"action": action, "reviewer": reviewer, "note": note,
                     "version": cur["version"], "content_sha256": self._sha(cur["content"]),
                     "at": _now()}
            if self._key is not None:
                entry["signature"] = self._sign(capability_id, cur["content"], action, reviewer)
            history = list(cur["metadata"].get("approval_history", [])) + [entry]
            meta = {**cur["metadata"], "approval_history": history,
                    "approval_status": "approved" if approve else "rejected"}
            self._conn.execute(
                "UPDATE capabilities SET approved=?, metadata=?, updated_at=? WHERE id=?",
                (int(approve), json.dumps(meta), _now(), capability_id))
            self._conn.commit()
            self._mark_snapshot(capability_id, cur["version"], approve)
            return self.get_capability(capability_id)

    def update_capability(self, capability_id: int, content: str = None,
                          utility_score: float = None, confidence: float = None,
                          metadata: Dict = None) -> int:
        """Update fields and bump version. Returns the new version.

        Metadata is merged into the existing metadata. Editing content resets
        approval for skills so a changed skill must be re-approved.
        """
        self._check_reserved(metadata)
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
                 json.dumps(new_meta), int(approved), version, _now(),
                 capability_id)
            )
            self._conn.commit()
        self._snapshot(capability_id, "edited")
        return version

    # -- Version history and rollback ----------------------------------------------
    #
    # Every create and edit writes a snapshot of the capability, so an earlier version can be
    # restored. A rollback is a recorded human act: it restores the old content as a NEW
    # version (the history is never rewritten), keeps the audit trail, and for a skill is
    # approved again only if that version had been approved, by the named reviewer.

    def _snapshot(self, capability_id: int, reason: str):
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                return
            self._conn.execute(
                "INSERT INTO capability_versions (capability_id, version, content, utility_score, "
                "confidence, approved, metadata, reason, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (capability_id, cur["version"], cur["content"], cur["utility_score"],
                 cur["confidence"], int(cur["approved"]), json.dumps(cur["metadata"]), reason,
                 _now()))
            self._conn.commit()

    def _mark_snapshot(self, capability_id: int, version: int, approved: bool):
        """Record the latest review decision on that version's snapshot, so a later rollback
        knows whether the version had been approved."""
        with self._lock:
            self._conn.execute(
                "UPDATE capability_versions SET approved=? WHERE capability_id=? AND version=?",
                (int(bool(approved)), capability_id, version))
            self._conn.commit()

    def get_versions(self, capability_id: int) -> List[Dict]:
        """Snapshots of a capability, oldest first. A database written before snapshots existed
        shows its live row as the only version, marked `no snapshot`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM capability_versions WHERE capability_id=? ORDER BY version, id",
                (capability_id,)).fetchall()
            cur = self.get_capability(capability_id)
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d["metadata"])
            d["approved"] = bool(d["approved"])
            out.append(d)
        if cur is not None and not any(v["version"] == cur["version"] for v in out):
            out.append({"capability_id": capability_id, "version": cur["version"],
                        "content": cur["content"], "utility_score": cur["utility_score"],
                        "confidence": cur["confidence"], "approved": cur["approved"],
                        "metadata": cur["metadata"], "reason": "no snapshot",
                        "created_at": cur["updated_at"]})
        return out

    def rollback_capability(self, capability_id: int, to_version: int, reviewer: str,
                            note: str = "", expected_version: int = None) -> int:
        """Restore the content of `to_version` as a new version. Returns the new version.

        `reviewer` is a named person, as in `review_capability` (not "auto", on the allow-list
        if one is set). `expected_version` is the version the reviewer saw; if the capability
        has moved on, StaleReview is raised. For a skill, the restored content is approved again
        by `reviewer` if `to_version` was approved, and is otherwise pending a review."""
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("a rollback needs a named reviewer")
        reviewer = reviewer.strip()
        if reviewer.lower() == AUTO_REVIEWER:
            raise ValueError(f"{AUTO_REVIEWER!r} is reserved for the pipeline")
        allowed = self.get_reviewers()
        if allowed is not None and reviewer not in allowed:
            raise ReviewerNotAllowed(f"{reviewer!r} is not an authorised reviewer")
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                raise KeyError(f"capability {capability_id} not found")
            if expected_version is not None and expected_version != cur["version"]:
                raise StaleReview(
                    f"capability {capability_id} is at version {cur['version']}, but the "
                    f"rollback was prepared for version {expected_version}; read it again")
            target = next((v for v in self.get_versions(capability_id)
                           if v["version"] == to_version), None)
            if target is None:
                raise KeyError(f"capability {capability_id} has no version {to_version}")
            if to_version == cur["version"]:
                raise ValueError(f"version {to_version} is already the current version")
            is_skill = cur["store_type"] == "skill"
            meta = dict(cur["metadata"])
            meta["rollback_history"] = list(meta.get("rollback_history", [])) + [{
                "from_version": cur["version"], "to_version": to_version, "reviewer": reviewer,
                "note": note, "at": _now(), "content_sha256": self._sha(target["content"])}]
            if is_skill:
                meta["approval_status"] = "pending"
            version = cur["version"] + 1
            self._conn.execute(
                "UPDATE capabilities SET content=?, utility_score=?, confidence=?, metadata=?, "
                "approved=?, version=?, updated_at=? WHERE id=?",
                (target["content"], target["utility_score"], target["confidence"],
                 json.dumps(meta), 0 if is_skill else int(target["approved"]), version, _now(),
                 capability_id))
            self._conn.commit()
        self._snapshot(capability_id, f"rollback to v{to_version}")
        if is_skill and target["approved"]:
            self._review(capability_id, True, reviewer, f"rollback to v{to_version}: {note}".strip(": "),
                         None, False, system=False)
        return version

    # -- Post-deployment observations and alarms ------------------------------------------
    #
    # What happened on tasks that ran while a capability was in use, and the alarms the monitor
    # (framework/monitoring.py) raised. Observations belong to a capability VERSION, so a
    # rollback or an edit starts a fresh record.

    def record_observation(self, capability_id: int, version: int, success: bool,
                           violation: bool = False, task_id: str = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO capability_observations (capability_id, version, success, violation, "
                "task_id, created_at) VALUES (?,?,?,?,?,?)",
                (capability_id, version, int(bool(success)), int(bool(violation)), task_id, _now()))
            self._conn.commit()
            return cur.lastrowid

    def get_observations(self, capability_id: int, version: int = None) -> List[Dict]:
        q, params = "SELECT * FROM capability_observations WHERE capability_id=?", [capability_id]
        if version is not None:
            q += " AND version=?"
            params.append(version)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", params).fetchall()
        return [dict(r) for r in rows]

    def record_alarm(self, capability_id: int, version: int, kind: str, detail: Dict) -> bool:
        """Record an alarm once per capability version and kind. Returns False if it was
        already recorded."""
        with self._lock:
            seen = self._conn.execute(
                "SELECT 1 FROM monitor_alarms WHERE capability_id=? AND version=? AND kind=?",
                (capability_id, version, kind)).fetchone()
            if seen:
                return False
            self._conn.execute(
                "INSERT INTO monitor_alarms (capability_id, version, kind, detail, created_at) "
                "VALUES (?,?,?,?,?)", (capability_id, version, kind, json.dumps(detail), _now()))
            self._conn.commit()
            return True

    def get_alarms(self, capability_id: int = None) -> List[Dict]:
        q, params = "SELECT * FROM monitor_alarms", []
        if capability_id is not None:
            q += " WHERE capability_id=?"
            params.append(capability_id)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"])
            out.append(d)
        return out

    def delete_capability(self, capability_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM capabilities WHERE id=?", (capability_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def approve_capability(self, capability_id: int, reviewer: str = None, note: str = ""):
        """Approve a capability. For a SKILL this is `review_capability` (a named
        `reviewer` is required, and it is recorded); for memory/knowledge it just
        sets the flag."""
        self._set_flag(capability_id, True, reviewer, note)

    def revoke_approval(self, capability_id: int, reviewer: str = None, note: str = ""):
        """Revoke approval. For a skill this is a recorded rejection."""
        self._set_flag(capability_id, False, reviewer, note)

    def _set_flag(self, capability_id, value, reviewer, note):
        with self._lock:
            cur = self.get_capability(capability_id)
            if cur is None:
                raise KeyError(f"capability {capability_id} not found")
            if cur["store_type"] == "skill":
                self.review_capability(capability_id, value, reviewer, note)
                return
            self._conn.execute(
                "UPDATE capabilities SET approved=?, updated_at=? WHERE id=?",
                (int(value), _now(), capability_id))
            self._conn.commit()
            self._mark_snapshot(capability_id, cur["version"], value)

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
                 reason, _now())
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

    def update_meta(self, key: str, fn) -> Any:
        """Atomic read-modify-write of one meta value: `fn(old_or_None) -> new`.
        Takes the database write lock first, so two connections (threads, or
        processes sharing the file) can never both read the same old value. If
        `fn` raises, nothing is written. Returns the new value."""
        with self._lock:
            self._conn.commit()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                r = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
                new = fn(json.loads(r["value"]) if r else None)
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, json.dumps(new)))
                self._conn.commit()
                return new
            except BaseException:
                self._conn.rollback()
                raise

    def store_id(self) -> str:
        """A random id fixed for the life of this database file."""
        return self.update_meta("store_id", lambda v: v or uuid.uuid4().hex)

    def register_alpha_budget(self, key: str):
        """Record that this store's error budget lives under `key`. A store has
        ONE budget: registering a different key later is refused, so two budgets
        cannot each claim the same guarantee."""
        def f(v):
            if v is not None and v != key:
                raise ValueError(f"this store already has an alpha budget under {v!r}; "
                                 f"a second one ({key!r}) would double the error it allows")
            return key
        self.update_meta("alpha_budget_key", f)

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
