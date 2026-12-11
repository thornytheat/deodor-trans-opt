"""Unit tests for tray_capture telemetry parsing, half-open windows, masks, and micro-lots."""

from __future__ import annotations

import unittest

from deodor_trans_opt.tray_capture import (
    TrayTelemetry,
    TrayWindowSpec,
    build_canonical_key,
    capture_window_trays,
    parse_tray_record,
    partition_by_column_shards,
    slice_micro_lots,
    sort_canonical_trays,
)


def _sample_dict(
    col: str = "COL-A1",
    level: int = 1,
    ts: int = 1000,
    seq: int = 1,
    state: str = "ACTIVE",
    shard: str = "shard-a1",
) -> dict:
    return {
        "column_id": col,
        "tray_level": level,
        "sample_epoch_ms": ts,
        "seq_no": seq,
        "oil_grade": "rapeseed_std",
        "tray_state": state,
        "oil_temp_c": 226.5,
        "vacuum_mbar": 2.2,
        "sparge_steam_pct": 1.5,
        "residence_min": 50.0,
        "linolenic_pct": 5.2,
        "observed_suppression": 0.84,
        "shard_id": shard,
    }


class TestTrayCapture(unittest.TestCase):
    def test_half_open_window_boundary_clipping(self) -> None:
        raw = [
            _sample_dict(ts=999, seq=1),
            _sample_dict(ts=1000, seq=2),
            _sample_dict(ts=1500, seq=3),
            _sample_dict(ts=2000, seq=4),
            _sample_dict(ts=2001, seq=5),
        ]
        ledger = capture_window_trays(raw, TrayWindowSpec(start_epoch_ms=1000, end_epoch_ms=2000))
        kept_ts = [t.sample_epoch_ms for t in ledger.trays]
        self.assertEqual(kept_ts, [1000, 1500])
        self.assertEqual(ledger.clipped_before_start, 1)
        self.assertEqual(ledger.clipped_at_or_after_end, 2)
        self.assertEqual(ledger.active_trays, 2)

    def test_adjacent_windows_never_double_count_boundary_sample(self) -> None:
        raw = [_sample_dict(ts=t, seq=i) for i, t in enumerate((1000, 1500, 2000, 2500, 3000))]
        w1 = capture_window_trays(raw, TrayWindowSpec(start_epoch_ms=1000, end_epoch_ms=2000))
        w2 = capture_window_trays(raw, TrayWindowSpec(start_epoch_ms=2000, end_epoch_ms=3000))
        keys_w1 = {t.canonical_key() for t in w1.trays}
        keys_w2 = {t.canonical_key() for t in w2.trays}
        self.assertEqual(keys_w1 & keys_w2, set())
        self.assertEqual(len(keys_w1 | keys_w2), 4)

    def test_inactive_and_padding_states_force_mask_false(self) -> None:
        raw = [
            _sample_dict(level=1, seq=1, state="ACTIVE"),
            _sample_dict(level=2, seq=2, state="PADDING"),
            _sample_dict(level=3, seq=3, state="EMPTY_BED"),
            _sample_dict(level=4, seq=4, state="MAINTENANCE"),
        ]
        ledger = capture_window_trays(raw)
        self.assertEqual(ledger.active_trays, 1)
        self.assertEqual(ledger.masked_trays, 3)
        self.assertTrue(ledger.trays[0].active_mask)
        self.assertTrue(all(not t.active_mask for t in ledger.trays[1:]))

    def test_canonical_sort_and_deduplication_prefers_active_record(self) -> None:
        dup_masked = _sample_dict(col="COL-B2", level=3, ts=1200, seq=9, state="PADDING")
        dup_active = _sample_dict(col="COL-B2", level=3, ts=1200, seq=9, state="ACTIVE")
        earlier = _sample_dict(col="COL-A1", level=1, ts=1300, seq=1, state="ACTIVE")
        ledger = capture_window_trays([dup_masked, earlier, dup_active])
        self.assertEqual(ledger.duplicate_keys_dropped, 1)
        self.assertEqual(len(ledger.trays), 2)
        self.assertEqual(ledger.trays[0].column_id, "COL-A1")
        self.assertTrue(ledger.trays[1].active_mask)

    def test_slice_micro_lots_with_tail_padding_preserves_active_count(self) -> None:
        trays = [parse_tray_record(_sample_dict(level=i + 1, seq=i)) for i in range(5)]
        lots = slice_micro_lots(trays, micro_batch_size=3, pad_tail_slots=True)
        self.assertEqual(len(lots), 2)
        self.assertEqual(lots[0].active_count, 3)
        self.assertEqual(lots[0].masked_count, 0)
        self.assertEqual(lots[1].active_count, 2)
        self.assertEqual(lots[1].masked_count, 1)
        self.assertEqual(len(lots[1].trays), 3)
        self.assertFalse(lots[1].trays[-1].active_mask)

    def test_partition_by_column_shards_is_order_independent(self) -> None:
        trays = [
            parse_tray_record(_sample_dict(col="COL-B1", level=2, seq=2, shard="sh-b")),
            parse_tray_record(_sample_dict(col="COL-A1", level=1, seq=1, shard="sh-a")),
            parse_tray_record(_sample_dict(col="COL-A1", level=3, seq=3, shard="sh-a")),
        ]
        p1 = partition_by_column_shards(trays)
        p2 = partition_by_column_shards(list(reversed(trays)))
        self.assertEqual(p1, p2)
        self.assertEqual(list(p1.keys()), ["sh-a", "sh-b"])
        self.assertEqual(sort_canonical_trays(trays)[0].canonical_key(), build_canonical_key(p1["sh-a"][0]))

    def test_window_spec_rejects_invalid_bounds_and_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            TrayWindowSpec(start_epoch_ms=2000, end_epoch_ms=2000)
        with self.assertRaises(ValueError):
            TrayWindowSpec(micro_batch_size=0)
        with self.assertRaises(ValueError):
            parse_tray_record({"column_id": "", "tray_level": 1})


if __name__ == "__main__":
    unittest.main()
