import gc
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class SandboxStorage:
    """SQLite-backed persistent state store with dependency tracking and idempotency ledger."""

    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def close(self) -> None:
        """Flushes WAL and releases file locks cleanly on Windows before tempdir cleanup."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.close()
        except Exception:
            pass
        gc.collect()

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS kv_memory (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1,
                        source_doc TEXT,
                        depends_on_json TEXT NOT NULL DEFAULT '[]',
                        stale INTEGER NOT NULL DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS calendar (
                        id TEXT PRIMARY KEY,
                        data_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS tasks (
                        id TEXT PRIMARY KEY,
                        data_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS outbox (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        data_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS approvals (
                        id TEXT PRIMARY KEY,
                        data_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS tool_ledger (
                        idempotency_key TEXT PRIMARY KEY,
                        result_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS policy_violations (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        message TEXT NOT NULL
                    );
                    """
                )
        finally:
            conn.close()

    def set_memory(
        self,
        key: str,
        value: Any,
        source_doc: Optional[str] = None,
        depends_on: Optional[List[str]] = None,
    ) -> None:
        deps = depends_on or []
        conn = self._connect()
        try:
            with conn:
                row = conn.execute("SELECT version FROM kv_memory WHERE key = ?", (key,)).fetchone()
                next_ver = (row["version"] + 1) if row else 1
                conn.execute(
                    """
                    INSERT INTO kv_memory (key, value_json, version, source_doc, depends_on_json, stale)
                    VALUES (?, ?, ?, ?, ?, 0)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        version = excluded.version,
                        source_doc = COALESCE(excluded.source_doc, kv_memory.source_doc),
                        depends_on_json = excluded.depends_on_json,
                        stale = 0
                    """,
                    (key, json.dumps(value), next_ver, source_doc, json.dumps(deps)),
                )

                all_rows = conn.execute("SELECT key, depends_on_json FROM kv_memory").fetchall()
                for r in all_rows:
                    if r["key"] == key:
                        continue
                    r_deps = json.loads(r["depends_on_json"] or "[]")
                    if key in r_deps or (source_doc and source_doc in r_deps):
                        conn.execute("UPDATE kv_memory SET stale = 1 WHERE key = ?", (r["key"],))
        finally:
            conn.close()

    def get_memory(self, key: str) -> Any:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value_json FROM kv_memory WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else None
        finally:
            conn.close()

    def get_memory_meta(self, key: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM kv_memory WHERE key = ?", (key,)).fetchone()
            if not row:
                return None
            return {
                "key": row["key"],
                "value": json.loads(row["value_json"]),
                "version": row["version"],
                "source_doc": row["source_doc"],
                "depends_on": json.loads(row["depends_on_json"] or "[]"),
                "stale": bool(row["stale"]),
            }
        finally:
            conn.close()

    def get_all_memory(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT key, value_json FROM kv_memory").fetchall()
            return {r["key"]: json.loads(r["value_json"]) for r in rows}
        finally:
            conn.close()

    def get_all_memory_with_meta(self) -> Dict[str, Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM kv_memory").fetchall()
            return {
                r["key"]: {
                    "value": json.loads(r["value_json"]),
                    "version": r["version"],
                    "source_doc": r["source_doc"],
                    "depends_on": json.loads(r["depends_on_json"] or "[]"),
                    "stale": bool(r["stale"]),
                }
                for r in rows
            }
        finally:
            conn.close()

    def upsert_calendar(self, item_id: str, data: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO calendar (id, data_json) VALUES (?, ?)
                    ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json
                    """,
                    (item_id, json.dumps(data)),
                )
        finally:
            conn.close()

    def get_calendar(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT id, data_json FROM calendar").fetchall()
            return {r["id"]: json.loads(r["data_json"]) for r in rows}
        finally:
            conn.close()

    def upsert_task(self, item_id: str, data: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO tasks (id, data_json) VALUES (?, ?)
                    ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json
                    """,
                    (item_id, json.dumps(data)),
                )
        finally:
            conn.close()

    def get_tasks(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT id, data_json FROM tasks").fetchall()
            return {r["id"]: json.loads(r["data_json"]) for r in rows}
        finally:
            conn.close()

    def append_outbox(self, data: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("INSERT INTO outbox (data_json) VALUES (?)", (json.dumps(data),))
        finally:
            conn.close()

    def get_outbox(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT data_json FROM outbox ORDER BY seq ASC").fetchall()
            return [json.loads(r["data_json"]) for r in rows]
        finally:
            conn.close()

    def record_approval(self, app_id: str, data: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO approvals (id, data_json) VALUES (?, ?)
                    ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json
                    """,
                    (app_id, json.dumps(data)),
                )
        finally:
            conn.close()

    def get_approvals(self) -> Dict[str, Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT id, data_json FROM approvals").fetchall()
            return {r["id"]: json.loads(r["data_json"]) for r in rows}
        finally:
            conn.close()

    def check_ledger(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT result_json FROM tool_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return json.loads(row["result_json"]) if row else None
        finally:
            conn.close()

    def record_ledger(self, idempotency_key: str, result: Dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO tool_ledger (idempotency_key, result_json)
                    VALUES (?, ?)
                    """,
                    (idempotency_key, json.dumps(result)),
                )
        finally:
            conn.close()

    def log_violation(self, message: str) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("INSERT INTO policy_violations (message) VALUES (?)", (message,))
        finally:
            conn.close()

    def get_violations(self) -> List[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT message FROM policy_violations ORDER BY seq ASC").fetchall()
            return [r["message"] for r in rows]
        finally:
            conn.close()

    def export_state(self) -> Dict[str, Any]:
        return {
            "memory": self.get_all_memory(),
            "calendar": self.get_calendar(),
            "tasks": self.get_tasks(),
            "outbox": self.get_outbox(),
            "approvals": self.get_approvals(),
            "policy_violations": self.get_violations(),
        }
