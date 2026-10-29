"""Transactional single-GPU queue and fail-closed budget, using separate DBs."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid

from .contracts import PRIORITIES, canonical, fingerprint, validate_run


class Database:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def transaction(self):
        con = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=10000")
        con.execute("PRAGMA synchronous=FULL")
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()


class Queue(Database):
    def __init__(self, path):
        super().__init__(path)
        with self.transaction() as c:
            c.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, request TEXT NOT NULL, "
                      "hash TEXT NOT NULL, priority INTEGER, state TEXT, segment INTEGER DEFAULT 0, "
                      "created REAL, generation INTEGER DEFAULT 0, artifact TEXT)")
            c.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active ON runs ((1)) "
                      "WHERE state='active'")
            c.execute("CREATE TABLE IF NOT EXISTS recovery_audit (run_id TEXT, evidence TEXT, at REAL)")

    def submit(self, request, urgent=False):
        request = validate_run(request, urgent)
        encoded, digest = canonical(request), fingerprint(request)
        with self.transaction() as c:
            row = c.execute("SELECT hash FROM runs WHERE id=?", (request["run_id"],)).fetchone()
            if row:
                if row["hash"] != digest:
                    raise ValueError("run ID already used for different content")
                return False
            c.execute("INSERT INTO runs(id,request,hash,priority,state,created) VALUES(?,?,?,?,?,?)",
                      (request["run_id"], encoded, digest, PRIORITIES[request["priority"]],
                       "queued", time.time()))
        return True

    def list(self):
        with self.transaction() as c:
            return [dict(r) for r in c.execute("SELECT * FROM runs ORDER BY priority DESC,created,id")]

    def claim(self):
        with self.transaction() as c:
            row = c.execute("SELECT * FROM runs WHERE state='active'").fetchone()
            if row:
                return dict(row)  # reattach, never launch a second identity
            # Recovery-required work retains exclusivity until an operator resolves it.
            if c.execute("SELECT 1 FROM runs WHERE state='recovery_required'").fetchone():
                return None
            row = c.execute("SELECT * FROM runs WHERE state='queued' "
                            "ORDER BY priority DESC,created,id LIMIT 1").fetchone()
            if not row:
                return None
            c.execute("UPDATE runs SET state='active',generation=generation+1 WHERE id=?", (row["id"],))
            return dict(c.execute("SELECT * FROM runs WHERE id=?", (row["id"],)).fetchone())

    def finish(self, run_id, generation, artifact):
        # Called only after verified durable artifact creation, not by observers or CI.
        if not isinstance(artifact, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact):
            raise ValueError("verified artifact digest required")
        with self.transaction() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row or row["state"] != "active" or row["generation"] != generation:
                raise ValueError("stale or inactive writer")
            continuous = json.loads(row["request"])["mode"] == "continuous"
            c.execute("UPDATE runs SET state=?,segment=segment+1,artifact=?,created=? WHERE id=?",
                      ("queued" if continuous else "completed", artifact, time.time(), run_id))

    def fail(self, run_id):
        with self.transaction() as c:
            c.execute("UPDATE runs SET state='recovery_required' WHERE id=? AND state='active'", (run_id,))

    def resolve_failure(self, run_id, evidence, confirmed_stopped=False):
        """Operator closes a failed attempt after confirming its writer is stopped.

        This never retries/overwrites state. A new request needs a new run ID.
        """
        if not confirmed_stopped or not isinstance(evidence, str) or not 1 <= len(evidence) <= 256:
            raise ValueError("confirmed stopped writer and evidence reference required")
        with self.transaction() as c:
            row = c.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row or row["state"] != "recovery_required":
                raise ValueError("run is not awaiting recovery")
            c.execute("INSERT INTO recovery_audit VALUES(?,?,?)", (run_id, evidence, time.time()))
            c.execute("UPDATE runs SET state='failed' WHERE id=?", (run_id,))


class Budget(Database):
    """Integer microdollars. Unknown charges persist across restarts and months.

    Explicit initialize/reconcile is required; service startup never resets the ledger.
    """
    def __init__(self, path, initialize=False):
        super().__init__(path)
        if initialize:
            with self.transaction() as c:
                c.execute("CREATE TABLE IF NOT EXISTS budget_meta (id INTEGER PRIMARY KEY, enabled INTEGER)")
                c.execute("INSERT OR IGNORE INTO budget_meta VALUES(1,0)")
                c.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, type TEXT, month TEXT, "
                          "day TEXT, reserved INTEGER, actual INTEGER, status TEXT, created REAL)")
                c.execute("CREATE TABLE IF NOT EXISTS usage (call_id TEXT PRIMARY KEY, details TEXT)")

    def enable_after_reconciliation(self):
        with self.transaction() as c:
            c.execute("UPDATE budget_meta SET enabled=1 WHERE id=1")

    def reserve(self, agent_type, maximum, now=None):
        if agent_type != "observer" or type(maximum) is not int or not 0 < maximum <= 100000:
            raise ValueError("unconfigured type or invalid reservation")
        now = now or datetime.now(timezone.utc)
        month, day = now.strftime("%Y-%m"), now.strftime("%Y-%m-%d")
        with self.transaction() as c:
            if not c.execute("SELECT enabled FROM budget_meta WHERE id=1").fetchone()[0]:
                raise ValueError("budget disabled pending reconciliation")
            # Unknown charges count in every new month until reconciled.
            rows = c.execute("SELECT * FROM calls WHERE month=? OR status!='settled'", (month,)).fetchall()
            total = sum(r["actual"] if r["status"] == "settled" else r["reserved"] for r in rows)
            own = sum(r["actual"] if r["status"] == "settled" else r["reserved"]
                      for r in rows if r["type"] == agent_type)
            if total + maximum > 18_000_000 or own + maximum > 16_000_000:
                raise ValueError("monthly budget exhausted")
            if c.execute("SELECT count(*) FROM calls WHERE day=?", (day,)).fetchone()[0] >= 72:
                raise ValueError("daily attempt cap reached")
            if c.execute("SELECT 1 FROM calls WHERE status='pending'").fetchone():
                raise ValueError("paid request already pending; reconcile before continuing")
            ident = uuid.uuid4().hex
            c.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?,?)",
                      (ident, agent_type, month, day, maximum, None, "pending", now.timestamp()))
            return ident

    def settle(self, ident, actual, details=None):
        if type(actual) is not int or actual < 0:
            raise ValueError("invalid charge")
        with self.transaction() as c:
            row = c.execute("SELECT * FROM calls WHERE id=?", (ident,)).fetchone()
            if not row or row["status"] != "pending":
                raise ValueError("unknown or already settled reservation")
            c.execute("UPDATE calls SET actual=?,status='settled' WHERE id=?", (actual, ident))
            c.execute("INSERT INTO usage VALUES(?,?)", (ident, canonical(details or {})))
            if actual > row["reserved"]:
                c.execute("UPDATE budget_meta SET enabled=0 WHERE id=1")

    def snapshot(self):
        with self.transaction() as c:
            return [dict(r) for r in c.execute("SELECT calls.*, usage.details FROM calls "
                                              "LEFT JOIN usage ON calls.id=usage.call_id ORDER BY created")]
