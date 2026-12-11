"""Tray telemetry ingestion, half-open window clipping, slot masking, and lot slicing."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .contracts import ACTIVE_TRAY_STATE, INACTIVE_TRAY_STATES, CaptureLedger, MicroLotSlice, TrayTelemetry, TrayWindowSpec


def _coerce_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(int(value))
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_canonical_key(tray: TrayTelemetry) -> tuple[str, int, int, int]:
    """Return canonical deterministic ordering key for a tray observation."""
    return (tray.column_id, tray.tray_level, tray.sample_epoch_ms, tray.seq_no)


def parse_tray_record(raw: Mapping[str, Any] | TrayTelemetry) -> TrayTelemetry:
    """Convert raw mapping or existing TrayTelemetry into a validated immutable record."""
    if isinstance(raw, TrayTelemetry):
        state_norm = raw.tray_state.strip().upper()
        is_active = raw.active_mask and (state_norm == ACTIVE_TRAY_STATE)
        return TrayTelemetry(
            column_id=raw.column_id.strip(), tray_level=int(raw.tray_level),
            sample_epoch_ms=int(raw.sample_epoch_ms), seq_no=int(raw.seq_no),
            oil_grade=raw.oil_grade.strip().lower(), tray_state=state_norm,
            oil_temp_c=raw.oil_temp_c, vacuum_mbar=raw.vacuum_mbar,
            sparge_steam_pct=raw.sparge_steam_pct, residence_min=raw.residence_min,
            linolenic_pct=raw.linolenic_pct, observed_suppression=float(raw.observed_suppression),
            shard_id=raw.shard_id.strip() or "shard-default", active_mask=is_active,
            offset_bias=float(raw.offset_bias),
        )

    column_id = str(raw.get("column_id", "")).strip()
    if not column_id:
        raise ValueError("column_id is required")
    tray_state = str(raw.get("tray_state", ACTIVE_TRAY_STATE)).strip().upper() or ACTIVE_TRAY_STATE
    raw_mask = raw.get("active_mask", True)
    explicit_mask = bool(raw_mask) if raw_mask is not None else True
    is_active = explicit_mask and tray_state == ACTIVE_TRAY_STATE and tray_state not in INACTIVE_TRAY_STATES
    obs_raw = _coerce_optional_float(raw.get("observed_suppression", 0.0))
    offset_raw = _coerce_optional_float(raw.get("offset_bias", 0.0))
    shard_id = str(raw.get("shard_id", f"shard-{column_id}")).strip() or f"shard-{column_id}"

    return TrayTelemetry(
        column_id=column_id, tray_level=int(raw.get("tray_level", 1)),
        sample_epoch_ms=int(raw.get("sample_epoch_ms", 0)), seq_no=int(raw.get("seq_no", 0)),
        oil_grade=str(raw.get("oil_grade", "rapeseed_std")).strip().lower() or "rapeseed_std",
        tray_state=tray_state, oil_temp_c=_coerce_optional_float(raw.get("oil_temp_c")),
        vacuum_mbar=_coerce_optional_float(raw.get("vacuum_mbar")),
        sparge_steam_pct=_coerce_optional_float(raw.get("sparge_steam_pct")),
        residence_min=_coerce_optional_float(raw.get("residence_min")),
        linolenic_pct=_coerce_optional_float(raw.get("linolenic_pct")),
        observed_suppression=0.0 if obs_raw is None else obs_raw,
        shard_id=shard_id, active_mask=is_active,
        offset_bias=0.0 if offset_raw is None else offset_raw,
    )


def sort_canonical_trays(trays: Iterable[TrayTelemetry]) -> list[TrayTelemetry]:
    """Deterministically sort tray telemetry records by canonical key."""
    return sorted(trays, key=build_canonical_key)


def _make_padding_slot(anchor: TrayTelemetry, pad_seq: int) -> TrayTelemetry:
    return TrayTelemetry(
        column_id=anchor.column_id, tray_level=anchor.tray_level,
        sample_epoch_ms=anchor.sample_epoch_ms, seq_no=anchor.seq_no + 100000 + pad_seq,
        oil_grade=anchor.oil_grade, tray_state="PADDING",
        oil_temp_c=0.0, vacuum_mbar=0.0, sparge_steam_pct=0.0, residence_min=0.0,
        linolenic_pct=0.0, observed_suppression=0.0, shard_id=anchor.shard_id,
        active_mask=False, offset_bias=0.0,
    )


def slice_micro_lots(
    trays: Iterable[TrayTelemetry],
    micro_batch_size: int = 8,
    pad_tail_slots: bool = False,
) -> tuple[MicroLotSlice, ...]:
    """Split canonical-ordered trays into fixed-capacity micro-batch slices."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    ordered = sort_canonical_trays(trays)
    if not ordered:
        return ()

    lots: list[MicroLotSlice] = []
    for lot_idx, start in enumerate(range(0, len(ordered), micro_batch_size)):
        chunk = list(ordered[start : start + micro_batch_size])
        if pad_tail_slots and len(chunk) < micro_batch_size:
            anchor = chunk[-1]
            for idx in range(micro_batch_size - len(chunk)):
                chunk.append(_make_padding_slot(anchor, idx + 1))
        active_cnt = sum(1 for item in chunk if item.active_mask)
        shard_ids = tuple(sorted({item.shard_id for item in chunk}))
        lots.append(MicroLotSlice(lot_idx, tuple(chunk), active_cnt, len(chunk) - active_cnt, shard_ids))
    return tuple(lots)


def capture_window_trays(
    raw_records: Iterable[Mapping[str, Any] | TrayTelemetry],
    window: TrayWindowSpec | None = None,
) -> CaptureLedger:
    """Ingest, half-open clip [start, end), deduplicate by canonical key, and slice lots."""
    spec = window or TrayWindowSpec()
    total_received = clipped_before = clipped_after = dup_dropped = 0
    by_key: dict[tuple[str, int, int, int], TrayTelemetry] = {}

    for raw in raw_records:
        total_received += 1
        record = parse_tray_record(raw)
        if spec.start_epoch_ms is not None and record.sample_epoch_ms < spec.start_epoch_ms:
            clipped_before += 1
            continue
        if spec.end_epoch_ms is not None and record.sample_epoch_ms >= spec.end_epoch_ms:
            clipped_after += 1
            continue
        ckey = record.canonical_key()
        if ckey in by_key:
            dup_dropped += 1
            if (not by_key[ckey].active_mask) and record.active_mask:
                by_key[ckey] = record
            continue
        by_key[ckey] = record

    ordered = sort_canonical_trays(by_key.values())
    active_trays = sum(1 for item in ordered if item.active_mask)
    lots = slice_micro_lots(ordered, micro_batch_size=spec.micro_batch_size, pad_tail_slots=spec.pad_tail_slots)
    return CaptureLedger(
        total_received=total_received, clipped_before_start=clipped_before,
        clipped_at_or_after_end=clipped_after, duplicate_keys_dropped=dup_dropped,
        active_trays=active_trays, masked_trays=len(ordered) - active_trays,
        trays=tuple(ordered), lots=lots,
    )


def partition_by_column_shards(
    trays: Iterable[TrayTelemetry],
    shard_buckets: int | None = None,
) -> dict[str, tuple[TrayTelemetry, ...]]:
    """Partition trays into deterministic shard groups by shard_id or column hash bucket."""
    grouped: dict[str, list[TrayTelemetry]] = {}
    for item in sort_canonical_trays(trays):
        if shard_buckets is not None and shard_buckets > 0:
            key = f"bucket-{(sum(ord(ch) for ch in item.column_id) + item.tray_level) % shard_buckets}"
        else:
            key = item.shard_id
        grouped.setdefault(key, []).append(item)
    return {k: tuple(grouped[k]) for k in sorted(grouped)}
