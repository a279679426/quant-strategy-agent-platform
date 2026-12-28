"""Process-safe admission control; does not modify experimental request bodies."""
import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path


class BudgetBlocked(RuntimeError):
    pass


class CallCapacityBusy(BudgetBlocked):
    pass


class CallBudget:
    def __init__(self, path, limit):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if int(limit) <= 0:
            raise ValueError("An explicit positive additional token allowance is required")
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, allowance INTEGER, halted TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, task TEXT, request_hash TEXT, "
                       "reserved INTEGER, charged INTEGER, status TEXT, details TEXT, created REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS retry_permits (parent_id TEXT PRIMARY KEY, reason TEXT, "
                       "created REAL, consumed_by TEXT)")
            db.execute("INSERT OR IGNORE INTO config VALUES (1, ?, '')", (int(limit),))
            if db.execute("SELECT allowance FROM config WHERE id=1").fetchone()[0] != int(limit):
                raise ValueError("Existing allowance differs; refusing to silently reset spending history")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, task, body, max_inflight=None):
        request_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        # UTF-8 byte count is a conservative admission estimate, not a provider billing guarantee.
        estimated = len(json.dumps(body.get("messages", []), ensure_ascii=False).encode()) + int(body["max_tokens"]) + 1024
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            allowance, halted = db.execute("SELECT allowance, halted FROM config WHERE id=1").fetchone()
            if halted:
                raise BudgetBlocked(halted)
            if max_inflight is not None:
                if int(max_inflight) < 1:
                    raise ValueError("max_inflight must be positive")
                active = db.execute("SELECT COUNT(*) FROM calls WHERE status='reserved'").fetchone()[0]
                if active >= max_inflight:
                    raise CallCapacityBusy("Waiting for the shared API concurrency slot")
            previous = db.execute("SELECT id, status FROM calls WHERE task=? AND request_hash=? ORDER BY created",
                                  (str(task), request_hash)).fetchall()
            permit = None
            if previous:
                if all(status in {"invalid_output", "http_error"} for _, status in previous):
                    permit = db.execute("SELECT parent_id FROM retry_permits WHERE parent_id=? AND consumed_by IS NULL",
                                        (previous[-1][0],)).fetchone()
                if not permit:
                    raise BudgetBlocked("Request already attempted; recover its saved response or audit before retrying")
            used = db.execute("SELECT COALESCE(SUM(charged),0) FROM calls").fetchone()[0]
            if used + estimated > allowance:
                raise BudgetBlocked("Additional token allowance cannot cover the next request reservation")
            call_id = uuid.uuid4().hex
            db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)",
                       (call_id, str(task), request_hash, estimated, estimated, "reserved", "{}", time.time()))
            if permit:
                db.execute("UPDATE retry_permits SET consumed_by=? WHERE parent_id=?", (call_id, permit[0]))
        return call_id

    def authorize_http_retry(self, call_id, reason, release_batch_stop=False):
        """One bounded retry for a transient HTTP response; retain uncertain billing reservation."""
        if not reason.strip():
            raise ValueError("Retry requires an audit reason")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT task,request_hash,status,details FROM calls WHERE id=?", (call_id,)).fetchone()
            if not row or row[2] != "http_error":
                raise ValueError("HTTP retry requires a recorded HTTP error")
            code = json.loads(row[3]).get("http_status")
            if code not in {500, 502, 503, 504, 550}:
                raise ValueError("This HTTP status is not eligible for a transient retry")
            attempts = db.execute("SELECT COUNT(*) FROM calls WHERE task=? AND request_hash=?", row[:2]).fetchone()[0]
            if attempts != 1:
                raise BudgetBlocked("The transient request has exhausted its one retry")
            halted = db.execute("SELECT halted FROM config WHERE id=1").fetchone()[0]
            if halted:
                if not release_batch_stop or not halted.startswith(f"HTTP {code}:"):
                    raise BudgetBlocked("A different batch stop must not be cleared by a transient retry")
                unresolved = db.execute("SELECT COUNT(*) FROM calls WHERE status IN ('reserved','uncertain')").fetchone()[0]
                others = db.execute(
                    "SELECT COUNT(*) FROM calls WHERE status IN ('http_error','invalid_output') AND id!=? "
                    "AND id NOT IN (SELECT parent_id FROM retry_permits WHERE consumed_by IS NOT NULL)", (call_id,)).fetchone()[0]
                if unresolved or others:
                    raise BudgetBlocked("Other unresolved calls require inspection before release")
            existing = db.execute("SELECT consumed_by FROM retry_permits WHERE parent_id=?", (call_id,)).fetchone()
            if existing and existing[0]:
                raise BudgetBlocked("Retry permit has already been consumed")
            db.execute("INSERT OR IGNORE INTO retry_permits VALUES (?,?,?,NULL)", (call_id, reason, time.time()))
            if release_batch_stop:
                db.execute("UPDATE config SET halted='' WHERE id=1")

    def halt(self, reason):
        with self.connect() as db:
            db.execute("UPDATE config SET halted=? WHERE id=1 AND halted=''", (reason,))

    def authorize_invalid_retry(self, call_id, reason):
        """Grant one audited retry without clearing charges or permitting uncertain requests."""
        if not reason.strip():
            raise ValueError("Retry requires an audit reason")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM calls WHERE id=?", (call_id,)).fetchone()
            if row is None or row[0] != "invalid_output":
                raise ValueError("Only an inspected invalid output can receive this retry permit")
            halted = db.execute("SELECT halted FROM config WHERE id=1").fetchone()[0]
            if halted and not halted.startswith("Model output invalid or truncated"):
                raise BudgetBlocked("A different stop reason still requires investigation")
            unresolved = db.execute("SELECT COUNT(*) FROM calls WHERE status IN ('reserved','uncertain')").fetchone()[0]
            if unresolved:
                raise BudgetBlocked("Outstanding or uncertain calls must be resolved before releasing the stop")
            other_invalid = db.execute(
                "SELECT COUNT(*) FROM calls WHERE status='invalid_output' AND id!=? "
                "AND id NOT IN (SELECT parent_id FROM retry_permits WHERE consumed_by IS NOT NULL)",
                (call_id,)).fetchone()[0]
            if other_invalid:
                raise BudgetBlocked("Other invalid outputs still require inspection")
            existing = db.execute("SELECT consumed_by FROM retry_permits WHERE parent_id=?", (call_id,)).fetchone()
            if existing and existing[0]:
                raise BudgetBlocked("The inspected response has already received its one retry")
            db.execute("INSERT OR IGNORE INTO retry_permits VALUES (?,?,?,NULL)", (call_id, reason, time.time()))
            db.execute("UPDATE config SET halted='' WHERE id=1")

    def finish(self, call_id, *, usage=None, status="completed", details=None, halt="", unbilled=False):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT reserved FROM calls WHERE id=?", (call_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown reservation")
            tokens = (usage or {}).get("total_tokens")
            charged = 0 if unbilled else int(tokens) if isinstance(tokens, (int, float)) and tokens >= 0 else row[0]
            db.execute("UPDATE calls SET charged=?, status=?, details=? WHERE id=?",
                       (charged, status, json.dumps({"usage": usage, **(details or {})}), call_id))
            if halt:
                db.execute("UPDATE config SET halted=? WHERE id=1", (halt,))

    def snapshot(self):
        with self.connect() as db:
            allowance, halted = db.execute("SELECT allowance, halted FROM config WHERE id=1").fetchone()
            charged, count = db.execute("SELECT COALESCE(SUM(charged),0), COUNT(*) FROM calls").fetchone()
            states = dict(db.execute("SELECT status, COUNT(*) FROM calls GROUP BY status").fetchall())
        return {"additional_token_allowance": allowance, "charged_or_reserved_tokens": charged,
                "http_attempts": count, "states": states, "halted": halted}
