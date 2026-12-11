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

from .contracts import (
    BatchSubmissionRecord,
    CommitOutcome,
    DeodorCheckpoint,
    RecipeVersionRecord,
    RevocationRecoveryPlan,
    RevocationRecord,
    ShardCommitEntry,
    StoreConflictError,
    StoreHealth,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS recipe_versions (recipe_version TEXT PRIMARY KEY, centers_json TEXT NOT NULL, scales_json TEXT NOT NULL, metadata_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS deodor_checkpoints (checkpoint_id TEXT PRIMARY KEY, column_group TEXT NOT NULL, recipe_version TEXT NOT NULL, revision_no INTEGER NOT NULL, idempotency_key TEXT NOT NULL UNIQUE, source_idempotency_key TEXT, params_json TEXT NOT NULL, effective_weight REAL NOT NULL, tray_count INTEGER NOT NULL, digest_sha256 TEXT NOT NULL, status TEXT NOT NULL, parent_checkpoint_id TEXT, created_at TEXT NOT NULL, UNIQUE(column_group, revision_no));"
    "CREATE TABLE IF NOT EXISTS shard_commits (commit_id TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL REFERENCES deodor_checkpoints(checkpoint_id), column_group TEXT NOT NULL, shard_id TEXT NOT NULL, tray_count INTEGER NOT NULL, effective_weight REAL NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_submissions (idempotency_key TEXT PRIMARY KEY, column_group TEXT NOT NULL, recipe_version TEXT NOT NULL, sequence_no INTEGER NOT NULL, request_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS revocation_ledger (revocation_id TEXT PRIMARY KEY, column_group TEXT NOT NULL, shard_id TEXT NOT NULL, rolled_back_checkpoint_id TEXT NOT NULL, restored_checkpoint_id TEXT NOT NULL, restored_revision_no INTEGER NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(column_group, shard_id));"
    "CREATE INDEX IF NOT EXISTS idx_ckpt_group_rev ON deodor_checkpoints(column_group, revision_no DESC);"
    "CREATE INDEX IF NOT EXISTS idx_shard_group_shard ON shard_commits(column_group, shard_id, status);"
    "CREATE INDEX IF NOT EXISTS idx_batch_group_seq ON batch_submissions(column_group, sequence_no);"
    "CREATE INDEX IF NOT EXISTS idx_rev_group_shard ON revocation_ledger(column_group, shard_id);"
)

# Columns added after the initial environment snapshot; applied lazily for pre-existing databases.
_COLUMN_MIGRATIONS = (
    ("deodor_checkpoints", "source_idempotency_key", "TEXT"),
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
            self._apply_column_migrations()
            self._conn.commit()

    def _apply_column_migrations(self) -> None:
        for table, column, decl in _COLUMN_MIGRATIONS:
            existing = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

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
        keys = row.keys()
        source_key = str(row["source_idempotency_key"]) if "source_idempotency_key" in keys and row["source_idempotency_key"] is not None else None
        return DeodorCheckpoint(
            str(row["checkpoint_id"]), str(row["column_group"]), str(row["recipe_version"]), int(row["revision_no"]),
            str(row["idempotency_key"]), ModelParameters.from_dict(json.loads(row["params_json"])),
            float(row["effective_weight"]), int(row["tray_count"]), str(row["digest_sha256"]),
            str(row["status"]), row["parent_checkpoint_id"], str(row["created_at"]),
            tuple(str(sr["shard_id"]) for sr in srows), source_key,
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
        parent_id: str | None, now: str, source_idempotency_key: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO deodor_checkpoints (checkpoint_id, column_group, recipe_version, revision_no, idempotency_key, "
            "source_idempotency_key, params_json, effective_weight, tray_count, digest_sha256, status, parent_checkpoint_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ckpt_id, column_group, recipe_version, revision_no, idempotency_key, source_idempotency_key,
             json.dumps(params.to_dict(), sort_keys=True),
             float(effective_weight), int(tray_count), digest_sha256, status, parent_id, now),
        )

    def commit_checkpoint(
        self, column_group: str, recipe_version: str, idempotency_key: str, expected_revision: int | None,
        params: ModelParameters, effective_weight: float, tray_count: int, digest_sha256: str,
        shard_entries: Iterable[ShardCommitEntry] = (), source_idempotency_key: str | None = None,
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
            self._insert_checkpoint_row(
                ckpt_id, column_group, recipe_version, next_rev, idempotency_key, params,
                effective_weight, tray_count, digest_sha256, "ACTIVE",
                active_parent.checkpoint_id if active_parent else None, now,
                source_idempotency_key=source_idempotency_key,
            )
            for entry in shard_entries:
                self._conn.execute(
                    "INSERT INTO shard_commits (commit_id, checkpoint_id, column_group, shard_id, tray_count, effective_weight, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (f"shc-{uuid.uuid4().hex[:12]}", ckpt_id, column_group, entry.shard_id, int(entry.tray_count), float(entry.effective_weight), entry.status, now),
                )
            self._conn.commit()
            saved = self.get_checkpoint(ckpt_id)
            assert saved is not None
            return CommitOutcome(saved, False)

    def save_batch_submission(
        self,
        column_group: str,
        recipe_version: str,
        idempotency_key: str,
        request_payload: dict[str, Any],
    ) -> BatchSubmissionRecord:
        """Persist the original batch request payload so a later revocation can replay it cleanly."""
        now = _utc_now()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM batch_submissions WHERE idempotency_key = ?", (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._hydrate_batch_submission(existing)
            seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(sequence_no), 0) AS max_seq FROM batch_submissions WHERE column_group = ?",
                (column_group,),
            ).fetchone()
            next_seq = int(seq_row["max_seq"]) + 1
            self._conn.execute(
                "INSERT INTO batch_submissions (idempotency_key, column_group, recipe_version, sequence_no, request_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (idempotency_key, column_group, recipe_version, next_seq,
                 json.dumps(request_payload, sort_keys=True, ensure_ascii=False), now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM batch_submissions WHERE idempotency_key = ?", (idempotency_key,),
            ).fetchone()
            return self._hydrate_batch_submission(row)

    def _hydrate_batch_submission(self, row: sqlite3.Row) -> BatchSubmissionRecord:
        return BatchSubmissionRecord(
            str(row["idempotency_key"]), str(row["column_group"]), str(row["recipe_version"]),
            int(row["sequence_no"]), json.loads(str(row["request_json"])), str(row["created_at"]),
        )

    def get_batch_submission(self, idempotency_key: str) -> BatchSubmissionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_submissions WHERE idempotency_key = ?", (idempotency_key,),
            ).fetchone()
        return None if row is None else self._hydrate_batch_submission(row)

    def list_batch_submissions(self, column_group: str) -> list[BatchSubmissionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_submissions WHERE column_group = ? ORDER BY sequence_no ASC", (column_group,),
            ).fetchall()
        return [self._hydrate_batch_submission(r) for r in rows]

    def active_revocation(self, column_group: str, shard_id: str) -> RevocationRecord | None:
        """Return the existing revocation ledger entry for a shard, enabling idempotent retries."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM revocation_ledger WHERE column_group = ? AND shard_id = ? ORDER BY restored_revision_no DESC LIMIT 1",
                (column_group, shard_id),
            ).fetchone()
        if row is None:
            return None
        return RevocationRecord(
            str(row["revocation_id"]), str(row["column_group"]), str(row["shard_id"]),
            str(row["rolled_back_checkpoint_id"]), str(row["restored_checkpoint_id"]),
            int(row["restored_revision_no"]), str(row["reason"]), str(row["created_at"]),
        )

    def list_revoked_shard_ids(self, column_group: str) -> tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT shard_id FROM revocation_ledger WHERE column_group = ? ORDER BY shard_id ASC",
                (column_group,),
            ).fetchall()
        return tuple(str(r["shard_id"]) for r in rows)

    def mark_checkpoints_rolled_back(self, column_group: str, from_revision_no: int) -> list[str]:
        """Mark every active/restored checkpoint at/after a revision as ROLLED_BACK; returns the affected ids."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT checkpoint_id FROM deodor_checkpoints WHERE column_group = ? AND revision_no >= ? "
                "AND status IN ('ACTIVE', 'RESTORED') ORDER BY revision_no ASC",
                (column_group, from_revision_no),
            ).fetchall()
            affected = [str(r["checkpoint_id"]) for r in rows]
            self._conn.execute(
                "UPDATE deodor_checkpoints SET status = 'ROLLED_BACK' WHERE column_group = ? AND revision_no >= ? "
                "AND status IN ('ACTIVE', 'RESTORED')",
                (column_group, from_revision_no),
            )
            self._conn.execute(
                "UPDATE shard_commits SET status = 'REVOKED' WHERE column_group = ? AND status = 'COMMITTED' "
                "AND checkpoint_id IN (SELECT checkpoint_id FROM deodor_checkpoints WHERE column_group = ? AND revision_no >= ?)",
                (column_group, column_group, from_revision_no),
            )
            self._conn.commit()
        return affected

    def next_revision_no(self, column_group: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(revision_no), 0) AS max_rev FROM deodor_checkpoints WHERE column_group = ?",
                (column_group,),
            ).fetchone()
        return int(row["max_rev"]) + 1

    def insert_restored_checkpoint(
        self,
        column_group: str,
        recipe_version: str,
        revocation_id: str,
        params: ModelParameters,
        effective_weight: float,
        tray_count: int,
        digest_sha256: str,
        parent_checkpoint_id: str | None,
        shard_entries: Iterable[ShardCommitEntry] = (),
        source_idempotency_key: str | None = None,
    ) -> DeodorCheckpoint:
        """Persist a RESTORED checkpoint produced by replay recovery and return the hydrated record."""
        with self._lock:
            next_rev = self.next_revision_no(column_group)
            now = _utc_now()
            restored_id = f"ckpt-{column_group}-{next_rev:04d}-rb-{uuid.uuid4().hex[:6]}"
            self._insert_checkpoint_row(
                restored_id, column_group, recipe_version, next_rev, f"rollback-{revocation_id}",
                params, effective_weight, tray_count, digest_sha256, "RESTORED", parent_checkpoint_id, now,
                source_idempotency_key=source_idempotency_key,
            )
            for entry in shard_entries:
                self._conn.execute(
                    "INSERT INTO shard_commits (commit_id, checkpoint_id, column_group, shard_id, tray_count, effective_weight, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (f"shc-{uuid.uuid4().hex[:12]}", restored_id, column_group, entry.shard_id,
                     int(entry.tray_count), float(entry.effective_weight), entry.status, now),
                )
            self._conn.commit()
            saved = self.get_checkpoint(restored_id)
            assert saved is not None
            return saved

    def insert_revocation_record(
        self,
        revocation_id: str,
        column_group: str,
        shard_id: str,
        reason: str,
        rolled_back_checkpoint_id: str,
        restored_checkpoint_id: str,
        restored_revision_no: int,
    ) -> RevocationRecord:
        """Append a revocation ledger entry (one logical revocation per column group + shard)."""
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO revocation_ledger (revocation_id, column_group, shard_id, rolled_back_checkpoint_id, "
                "restored_checkpoint_id, restored_revision_no, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (revocation_id, column_group, shard_id, rolled_back_checkpoint_id, restored_checkpoint_id,
                 restored_revision_no, reason, now),
            )
            self._conn.commit()
        return RevocationRecord(
            revocation_id, column_group, shard_id, rolled_back_checkpoint_id, restored_checkpoint_id, restored_revision_no, reason, now,
        )

    def plan_revocation_recovery(self, column_group: str, shard_id: str) -> RevocationRecoveryPlan | None:
        """Locate the tainted checkpoint and enumerate affected batches without mutating any state.

        Returns ``None`` when the shard has no active committed checkpoint (e.g. already revoked).
        A prior revocation ledger entry, when present, makes the plan an idempotent replay.

        When earlier revocations already recovered the column group, recovery is anchored at the
        current recovered baseline: only batches at/after the newly tainted checkpoint are replayed,
        and every previously revoked shard stays excluded throughout the replay.
        """
        with self._lock:
            target = self._conn.execute(
                "SELECT dc.* FROM deodor_checkpoints dc JOIN shard_commits sc ON sc.checkpoint_id = dc.checkpoint_id "
                "WHERE dc.column_group = ? AND sc.shard_id = ? AND sc.status = 'COMMITTED' AND dc.status IN ('ACTIVE', 'RESTORED') "
                "ORDER BY dc.revision_no ASC LIMIT 1",
                (column_group, shard_id),
            ).fetchone()
            if target is None:
                return None
            tainted = self._hydrate_checkpoint(target)
            clean_row = self._conn.execute(
                "SELECT * FROM deodor_checkpoints WHERE column_group = ? AND revision_no < ? AND status IN ('ACTIVE', 'RESTORED') "
                "ORDER BY revision_no DESC LIMIT 1",
                (column_group, tainted.revision_no),
            ).fetchone()
            clean_ancestor = None if clean_row is None else self._hydrate_checkpoint(clean_row)

            # Replay checkpoints keep the original submission key in source_idempotency_key, so a
            # tainted batch recovered by an earlier revocation still maps to its original sequence.
            tainted_source_key = tainted.source_idempotency_key or tainted.idempotency_key
            anchor_seq_row = self._conn.execute(
                "SELECT COALESCE(MIN(sequence_no), 1) AS anchor_seq FROM batch_submissions "
                "WHERE column_group = ? AND idempotency_key = ?",
                (column_group, tainted_source_key),
            ).fetchone()
            anchor_seq = int(anchor_seq_row["anchor_seq"])
            # Replay checkpoints carry "#replay-..." keys; map them back to their original sequence.
            batch_rows = self._conn.execute(
                "SELECT bs.* FROM batch_submissions bs WHERE bs.column_group = ? AND bs.sequence_no >= ? "
                "ORDER BY bs.sequence_no ASC",
                (column_group, anchor_seq),
            ).fetchall()
            affected = tuple(self._hydrate_batch_submission(r) for r in batch_rows)
            prior = self.active_revocation(column_group, shard_id)
            revoked_ids = tuple(
                str(r["shard_id"]) for r in self._conn.execute(
                    "SELECT DISTINCT shard_id FROM revocation_ledger WHERE column_group = ? ORDER BY shard_id ASC",
                    (column_group,),
                ).fetchall()
            )
        placeholder = RevocationRecord("", column_group, shard_id, tainted.checkpoint_id, "", 0, "", "")
        return RevocationRecoveryPlan(
            prior or placeholder, tainted, clean_ancestor, affected, revoked_ids, prior is not None,
        )

    def revoke_shard(self, column_group: str, shard_id: str, reason: str, fallback_params: ModelParameters) -> RevocationRecord:
        """Revoke a faulty/late shard commit and roll back the column group to a clean parent snapshot.

        Idempotent: retrying the same ``(column_group, shard_id)`` returns the original ledger
        entry instead of raising, and never applies a second rollback.
        """
        with self._lock:
            prior = self.active_revocation(column_group, shard_id)
            if prior is not None:
                return prior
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
            next_rev = self.next_revision_no(column_group)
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
