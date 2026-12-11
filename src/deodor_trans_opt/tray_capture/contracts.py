"""Data contracts for deodorizer column tray telemetry capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACTIVE_TRAY_STATE = "ACTIVE"
INACTIVE_TRAY_STATES = frozenset({"PADDING", "EMPTY_BED", "MAINTENANCE", "BYPASS"})


@dataclass(frozen=True)
class TrayTelemetry:
    """Single packed-bed or sieve-tray telemetry observation inside a deodorizer."""

    column_id: str
    tray_level: int
    sample_epoch_ms: int
    seq_no: int
    oil_grade: str
    tray_state: str
    oil_temp_c: float | None
    vacuum_mbar: float | None
    sparge_steam_pct: float | None
    residence_min: float | None
    linolenic_pct: float | None
    observed_suppression: float
    shard_id: str = "shard-default"
    active_mask: bool = True
    offset_bias: float = 0.0

    def canonical_key(self) -> tuple[str, int, int, int]:
        return (self.column_id, self.tray_level, self.sample_epoch_ms, self.seq_no)

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_id": self.column_id, "tray_level": self.tray_level,
            "sample_epoch_ms": self.sample_epoch_ms, "seq_no": self.seq_no,
            "oil_grade": self.oil_grade, "tray_state": self.tray_state,
            "oil_temp_c": self.oil_temp_c, "vacuum_mbar": self.vacuum_mbar,
            "sparge_steam_pct": self.sparge_steam_pct, "residence_min": self.residence_min,
            "linolenic_pct": self.linolenic_pct, "observed_suppression": self.observed_suppression,
            "shard_id": self.shard_id, "active_mask": self.active_mask, "offset_bias": self.offset_bias,
        }


@dataclass(frozen=True)
class TrayWindowSpec:
    """Half-open capture window [start_epoch_ms, end_epoch_ms) and slicing config."""

    start_epoch_ms: int | None = None
    end_epoch_ms: int | None = None
    micro_batch_size: int = 8
    pad_tail_slots: bool = False

    def __post_init__(self) -> None:
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.start_epoch_ms is not None and self.end_epoch_ms is not None and self.end_epoch_ms <= self.start_epoch_ms:
            raise ValueError("end_epoch_ms must be strictly greater than start_epoch_ms")


@dataclass(frozen=True)
class MicroLotSlice:
    """Deterministic micro-batch slice preserving active vs masked slot accounting."""

    lot_index: int
    trays: tuple[TrayTelemetry, ...]
    active_count: int
    masked_count: int
    shard_ids: tuple[str, ...]

    def canonical_bounds(self) -> tuple[tuple[str, int, int, int] | None, tuple[str, int, int, int] | None]:
        return (None, None) if not self.trays else (self.trays[0].canonical_key(), self.trays[-1].canonical_key())


@dataclass(frozen=True)
class CaptureLedger:
    """Summary of window clipping, masking, deduplication, and micro-lot partitioning."""

    total_received: int
    clipped_before_start: int
    clipped_at_or_after_end: int
    duplicate_keys_dropped: int
    active_trays: int
    masked_trays: int
    trays: tuple[TrayTelemetry, ...] = field(default_factory=tuple)
    lots: tuple[MicroLotSlice, ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, int]:
        return {
            "total_received": self.total_received, "clipped_before_start": self.clipped_before_start,
            "clipped_at_or_after_end": self.clipped_at_or_after_end, "duplicate_keys_dropped": self.duplicate_keys_dropped,
            "active_trays": self.active_trays, "masked_trays": self.masked_trays, "lot_count": len(self.lots),
        }
