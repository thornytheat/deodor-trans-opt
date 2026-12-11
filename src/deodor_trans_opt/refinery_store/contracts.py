"""Data contracts and exceptions for SQLite WAL deodorizer checkpoint storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from deodor_trans_opt.isomer_accum.contracts import ModelParameters


class StoreConflictError(RuntimeError):
    """Raised when optimistic locking detects a concurrent revision update."""

    def __init__(self, column_group: str, expected_revision: int, actual_revision: int) -> None:
        self.column_group = column_group
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(f"optimistic revision conflict for {column_group}: expected {expected_revision}, actual {actual_revision}")


@dataclass(frozen=True)
class RecipeVersionRecord:
    """Persisted deodorizer feature scaling recipe version."""

    recipe_version: str
    centers: dict[str, float]
    scales: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"recipe_version": self.recipe_version, "centers": dict(self.centers), "scales": dict(self.scales), "metadata": dict(self.metadata), "created_at": self.created_at}


@dataclass(frozen=True)
class ShardCommitEntry:
    """Single shard contribution linked to a persisted deodorizer checkpoint."""

    shard_id: str
    tray_count: int
    effective_weight: float
    status: str = "COMMITTED"


@dataclass(frozen=True)
class DeodorCheckpoint:
    """Persisted model weight checkpoint for a deodorizer column group."""

    checkpoint_id: str
    column_group: str
    recipe_version: str
    revision_no: int
    idempotency_key: str
    params: ModelParameters
    effective_weight: float
    tray_count: int
    digest_sha256: str
    status: str
    parent_checkpoint_id: str | None
    created_at: str
    shard_ids: tuple[str, ...] = field(default_factory=tuple)
    source_idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "column_group": self.column_group,
            "recipe_version": self.recipe_version, "revision_no": self.revision_no,
            "idempotency_key": self.idempotency_key, "source_idempotency_key": self.source_idempotency_key,
            "params": self.params.to_dict(),
            "effective_weight": self.effective_weight, "tray_count": self.tray_count,
            "digest_sha256": self.digest_sha256, "status": self.status,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "created_at": self.created_at, "shard_ids": list(self.shard_ids),
        }


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing a deodorizer checkpoint with idempotency telemetry."""

    checkpoint: DeodorCheckpoint
    idempotent_replay: bool


@dataclass(frozen=True)
class RevocationRecord:
    """Audit record created when a faulty or late shard triggers checkpoint rollback."""

    revocation_id: str
    column_group: str
    shard_id: str
    rolled_back_checkpoint_id: str
    restored_checkpoint_id: str
    restored_revision_no: int
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "revocation_id": self.revocation_id, "column_group": self.column_group, "shard_id": self.shard_id,
            "rolled_back_checkpoint_id": self.rolled_back_checkpoint_id,
            "restored_checkpoint_id": self.restored_checkpoint_id,
            "restored_revision_no": self.restored_revision_no, "reason": self.reason, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BatchSubmissionRecord:
    """Persisted original batch submission request used for clean replay after a shard revocation."""

    idempotency_key: str
    column_group: str
    recipe_version: str
    sequence_no: int
    request_payload: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key, "column_group": self.column_group,
            "recipe_version": self.recipe_version, "sequence_no": self.sequence_no,
            "request_payload": dict(self.request_payload), "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RevocationRecoveryPlan:
    """Scope of a shard revocation: the tainted checkpoint, clean ancestor, and affected downstream batches."""

    record: RevocationRecord
    tainted_checkpoint: DeodorCheckpoint
    clean_ancestor: DeodorCheckpoint | None
    affected_batches: tuple[BatchSubmissionRecord, ...]
    revoked_shard_ids: tuple[str, ...]
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "tainted_checkpoint_id": self.tainted_checkpoint.checkpoint_id,
            "tainted_revision_no": self.tainted_checkpoint.revision_no,
            "clean_ancestor_checkpoint_id": None if self.clean_ancestor is None else self.clean_ancestor.checkpoint_id,
            "affected_idempotency_keys": [item.idempotency_key for item in self.affected_batches],
            "affected_revision_count": len(self.affected_batches),
            "revoked_shard_ids": list(self.revoked_shard_ids),
            "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class StoreHealth:
    """SQLite WAL health summary for diagnostics."""

    db_path: str
    journal_mode: str
    recipe_count: int
    checkpoint_count: int
    revocation_count: int
