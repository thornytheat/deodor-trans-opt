"""SQLite WAL persistence with idempotency keys, optimistic locking, and shard rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from deodor_trans_opt.isomer_accum.contracts import ModelParameters

from .contracts import CommitOutcome, DeodorCheckpoint, RecipeVersionRecord, RevocationRecord, ShardCommitEntry, StoreConflictError, StoreHealth

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS recipe_versions (recipe_version TEXT PRIMARY KEY, centers_json TEXT NOT NULL, scales_json TEXT NOT NULL, metadata_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS deodor_checkpoints (checkpoint_id TEXT PRIMARY KEY, column_group TEXT NOT NULL, recipe_version TEXT NOT NULL, revision_no INTEGER NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, params_json TEXT NOT NULL, effective_weight REAL NOT NULL, tray_count INTEGER NOT NULL, digest_sha256 TEXT NOT NULL, status TEXT NOT NULL, parent_checkpoint_id TEXT, created_at TEXT NOT NULL, UNIQUE(column_group, revision_no));"
    "CREATE TABLE IF NOT EXISTS shard_commits (commit_id TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL REFERENCES deodor_checkpoints(checkpoint_id), column_group TEXT NOT NULL, shard_id TEXT NOT NULL, tray_count INTEGER NOT NULL, effective_weight REAL NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS revocation_ledger (revocation_id TEXT PRIMARY KEY, column_group TEXT NOT NULL, shard_id TEXT NOT NULL, rolled_back_checkpoint_id TEXT NOT NULL, restored_checkpoint_id TEXT NOT NULL, restored_revision_no INTEGER NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE INDEX IF NOT EXISTS idx_ckpt_group_rev ON deodor_checkpoints(column_group, revision_no DESC);"
    "CREATE INDEX IF NOT EXISTS idx_shard_group_shard ON shard_commits(column_group, shard_id, status);"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class RefineryStore:
    """Thread-safe SQLite WAL store for deodorizer recipes, checkpoints, and revocations."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            mode_row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
            self._journal_mode = str(mode_row[0]).lower() if mode_row else "memory"
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_recipe_version(self, recipe_version: str, centers: dict[str, float], scales: dict[str, float], metadata: dict[str, Any] | None = None) -> RecipeVersionRecord:
        now, meta = _utc_now(), dict(metadata or {})
        with self._lock:
            self._conn.execute(
                "INSERT INTO recipe_versions (recipe_version, centers_json, scales_json, metadata_json, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(recipe_version) DO UPDATE SET centers_json=excluded.centers_json, scales_json=excluded.scales_json, metadata_json=excluded.metadata_json",
                (recipe_version, json.dumps(centers, sort_keys=True), json.dumps(scales, sort_keys=True), json.dumps(meta, sort_keys=True), now),
            )
            self._conn.commit()
        return RecipeVersionRecord(recipe_version, dict(centers), dict(scales), meta, now)

    def _hydrate_recipe(self, row: sqlite3.Row) -> RecipeVersionRecord:
        return RecipeVersionRecord(str(row["recipe_version"]), json.loads(row["centers_json"]), json.loads(row["scales_json"]), json.loads(row["metadata_json"]), str(row["created_at"]))

    def get_recipe_version(self, recipe_version: str) -> RecipeVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM recipe_versions WHERE recipe_version = ?", (recipe_version,)).fetchone()
        return None if row is None else self._hydrate_recipe(row)

    def list_recipe_versions(self) -> list[RecipeVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM recipe_versions ORDER BY recipe_version ASC").fetchall()
        return [self._hydrate_recipe(r) for r in rows]

    def _hydrate_checkpoint(self, row: sqlite3.Row) -> DeodorCheckpoint:
        srows = self._conn.execute("SELECT shard_id FROM shard_commits WHERE checkpoint_id = ? ORDER BY shard_id ASC", (row["checkpoint_id"],)).fetchall()
        return DeodorCheckpoint(
            str(row["checkpoint_id"]), str(row["column_group"]), str(row["recipe_version"]), int(row["revision_no"]),
            str(row["idempotency_key"]), ModelParameters.from_dict(json.loads(row["params_json"])),
            float(row["effective_weight"]), int(row["tray_count"]), str(row["digest_sha256"]),
            str(row["status"]), row["parent_checkpoint_id"], str(row["created_at"]), tuple(str(sr["shard_id"]) for sr in srows),
        )

    def latest_checkpoint(self, column_group: str) -> DeodorCheckpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM deodor_checkpoints WHERE column_group = ? AND status IN ('ACTIVE', 'RESTORED') ORDER BY revision_no DESC LIMIT 1",
                (column_group,),
            ).fetchone()
            return None if row is None else self._hydrate_checkpoint(row)

    def get_checkpoint(self, checkpoint_id: str) -> DeodorCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM deodor_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            return None if row is None else self._hydrate_checkpoint(row)

    def list_checkpoints(self, column_group: str | None = None, recipe_version: str | None = None, limit: int = 20) -> list[DeodorCheckpoint]:
        clauses, params = [], []
        if column_group:
            clauses.append("column_group = ?")
            params.append(column_group)
        if recipe_version:
            clauses.append("recipe_version = ?")
            params.append(recipe_version)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(200, int(limit))))
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM deodor_checkpoints {where_sql} ORDER BY revision_no DESC, created_at DESC LIMIT ?", tuple(params)).fetchall()
            return [self._hydrate_checkpoint(r) for r in rows]

    def _insert_checkpoint_row(
        self, ckpt_id: str, column_group: str, recipe_version: str, revision_no: int, idempotency_key: str,
        params: ModelParameters, effective_weight: float, tray_count: int, digest_sha256: str, status: str,
        parent_id: str | None, now: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO deodor_checkpoints (checkpoint_id, column_group, recipe_version, revision_no, idempotency_key, "
            "params_json, effective_weight, tray_count, digest_sha256, status, parent_checkpoint_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ckpt_id, column_group, recipe_version, revision_no, idempotency_key, json.dumps(params.to_dict(), sort_keys=True),
             float(effective_weight), int(tray_count), digest_sha256, status, parent_id, now),
        )

    def commit_checkpoint(
        self, column_group: str, recipe_version: str, idempotency_key: str, expected_revision: int | None,
        params: ModelParameters, effective_weight: float, tray_count: int, digest_sha256: str,
        shard_entries: Iterable[ShardCommitEntry] = (),
    ) -> CommitOutcome:
        """Persist a new checkpoint with idempotency check and optimistic revision lock."""
        with self._lock:
            existing = self._conn.execute("SELECT * FROM deodor_checkpoints WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if existing is not None:
                return CommitOutcome(self._hydrate_checkpoint(existing), True)
            max_row = self._conn.execute("SELECT COALESCE(MAX(revision_no), 0) AS max_rev FROM deodor_checkpoints WHERE column_group = ?", (column_group,)).fetchone()
            actual_rev = int(max_row["max_rev"]) if max_row else 0
            if expected_revision is not None and actual_rev != expected_revision:
                raise StoreConflictError(column_group, expected_revision, actual_rev)
            active_parent = self.latest_checkpoint(column_group)
            next_rev, now = actual_rev + 1, _utc_now()
            ckpt_id = f"ckpt-{column_group}-{next_rev:04d}-{uuid.uuid4().hex[:8]}"
            self._insert_checkpoint_row(ckpt_id, column_group, recipe_version, next_rev, idempotency_key, params, effective_weight, tray_count, digest_sha256, "ACTIVE", active_parent.checkpoint_id if active_parent else None, now)
            for entry in shard_entries:
                self._conn.execute(
                    "INSERT INTO shard_commits (commit_id, checkpoint_id, column_group, shard_id, tray_count, effective_weight, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (f"shc-{uuid.uuid4().hex[:12]}", ckpt_id, column_group, entry.shard_id, int(entry.tray_count), float(entry.effective_weight), entry.status, now),
                )
            self._conn.commit()
            saved = self.get_checkpoint(ckpt_id)
            assert saved is not None
            return CommitOutcome(saved, False)

    def revoke_shard(self, column_group: str, shard_id: str, reason: str, fallback_params: ModelParameters) -> RevocationRecord:
        """Revoke a faulty/late shard commit and roll back the column group to a clean parent snapshot."""
        with self._lock:
            target = self._conn.execute(
                "SELECT dc.* FROM deodor_checkpoints dc JOIN shard_commits sc ON sc.checkpoint_id = dc.checkpoint_id "
                "WHERE dc.column_group = ? AND sc.shard_id = ? AND sc.status = 'COMMITTED' AND dc.status IN ('ACTIVE', 'RESTORED') "
                "ORDER BY dc.revision_no DESC LIMIT 1",
                (column_group, shard_id),
            ).fetchone()
            if target is None:
                raise KeyError(f"no active committed shard '{shard_id}' in column_group '{column_group}'")
            target_rev, target_ckpt_id = int(target["revision_no"]), str(target["checkpoint_id"])
            clean = self._conn.execute(
                "SELECT * FROM deodor_checkpoints WHERE column_group = ? AND revision_no < ? AND status IN ('ACTIVE', 'RESTORED') ORDER BY revision_no DESC LIMIT 1",
                (column_group, target_rev),
            ).fetchone()
            if clean is not None:
                r_params, r_ver = ModelParameters.from_dict(json.loads(clean["params_json"])), str(clean["recipe_version"])
                r_w, r_cnt, r_dig, r_parent = float(clean["effective_weight"]), int(clean["tray_count"]), str(clean["digest_sha256"]), str(clean["checkpoint_id"])
            else:
                r_params, r_ver, r_w, r_cnt, r_dig, r_parent = fallback_params, fallback_params.recipe_version, 0.0, 0, "baseline-rollback", None

            self._conn.execute("UPDATE shard_commits SET status = 'REVOKED' WHERE column_group = ? AND shard_id = ? AND status = 'COMMITTED'", (column_group, shard_id))
            self._conn.execute("UPDATE deodor_checkpoints SET status = 'ROLLED_BACK' WHERE column_group = ? AND revision_no >= ? AND status IN ('ACTIVE', 'RESTORED')", (column_group, target_rev))
            next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision_no), 0) FROM deodor_checkpoints WHERE column_group = ?", (column_group,)).fetchone()[0]) + 1
            now, rev_id = _utc_now(), f"rev-{uuid.uuid4().hex[:10]}"
            restored_id = f"ckpt-{column_group}-{next_rev:04d}-rb-{uuid.uuid4().hex[:6]}"
            self._insert_checkpoint_row(restored_id, column_group, r_ver, next_rev, f"rollback-{rev_id}", r_params, r_w, r_cnt, r_dig, "RESTORED", r_parent, now)
            self._conn.execute(
                "INSERT INTO revocation_ledger (revocation_id, column_group, shard_id, rolled_back_checkpoint_id, restored_checkpoint_id, restored_revision_no, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rev_id, column_group, shard_id, target_ckpt_id, restored_id, next_rev, reason, now),
            )
            self._conn.commit()
            return RevocationRecord(rev_id, column_group, shard_id, target_ckpt_id, restored_id, next_rev, reason, now)

    def health_snapshot(self) -> StoreHealth:
        with self._lock:
            r_cnt = int(self._conn.execute("SELECT COUNT(*) FROM recipe_versions").fetchone()[0])
            c_cnt = int(self._conn.execute("SELECT COUNT(*) FROM deodor_checkpoints").fetchone()[0])
            v_cnt = int(self._conn.execute("SELECT COUNT(*) FROM revocation_ledger").fetchone()[0])
        return StoreHealth(self._db_path, self._journal_mode, r_cnt, c_cnt, v_cnt)
