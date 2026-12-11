"""Public API for deodorizer column tray telemetry capture and window slicing."""

from .contracts import ACTIVE_TRAY_STATE, INACTIVE_TRAY_STATES, CaptureLedger, MicroLotSlice, TrayTelemetry, TrayWindowSpec
from .service import build_canonical_key, capture_window_trays, parse_tray_record, partition_by_column_shards, slice_micro_lots, sort_canonical_trays

__all__ = [
    "ACTIVE_TRAY_STATE", "INACTIVE_TRAY_STATES", "CaptureLedger", "MicroLotSlice",
    "TrayTelemetry", "TrayWindowSpec", "build_canonical_key", "capture_window_trays",
    "parse_tray_record", "partition_by_column_shards", "slice_micro_lots", "sort_canonical_trays",
]
