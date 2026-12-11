"""Unit tests for column_merge deterministic reduction, offset stability, and shard merging."""

from __future__ import annotations

import random
import unittest

from deodor_trans_opt.column_merge import (
    DualSumPair,
    accumulate_shard_stats,
    dual_add_scalar,
    dual_merge,
    merge_shard_stats,
    reduce_offset_signal_moment,
    summarize_merged_moment,
)
from deodor_trans_opt.sparge_norm import build_default_recipe, normalize_tray_batch
from deodor_trans_opt.tray_capture import TrayTelemetry, partition_by_column_shards


def _make_trays(n: int = 24, include_pad: bool = False) -> list[TrayTelemetry]:
    trays: list[TrayTelemetry] = []
    cols = ("COL-A1", "COL-A2", "COL-B1")
    for idx in range(n):
        col = cols[idx % len(cols)]
        is_pad = include_pad and (idx % 6 == 5)
        trays.append(
            TrayTelemetry(
                column_id=col,
                tray_level=(idx % 6) + 1,
                sample_epoch_ms=1712700000000 + idx * 1000,
                seq_no=idx,
                oil_grade="rapeseed_std",
                tray_state="PADDING" if is_pad else "ACTIVE",
                oil_temp_c=0.0 if is_pad else 218.0 + (idx * 1.1),
                vacuum_mbar=0.0 if is_pad else 1.8 + (idx % 5) * 0.25,
                sparge_steam_pct=0.0 if is_pad else 1.1 + (idx % 4) * 0.2,
                residence_min=0.0 if is_pad else 42.0 + (idx % 7) * 3.0,
                linolenic_pct=0.0 if is_pad else 4.5 + (idx % 3) * 0.6,
                observed_suppression=0.0 if is_pad else 0.72 + (idx % 9) * 0.02,
                shard_id=f"shard-{col}",
                active_mask=not is_pad,
                offset_bias=1e9 + idx * 1e-5,
            )
        )
    return trays


class TestColumnMerge(unittest.TestCase):
    def test_large_offset_signal_preserves_small_delta_and_variance(self) -> None:
        values = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0]
        anchor, shifted_mean, variance = reduce_offset_signal_moment(values)
        self.assertEqual(anchor, values[0])
        self.assertAlmostEqual(shifted_mean, 1.5, delta=1e-12)
        self.assertAlmostEqual(variance, 1.25, delta=1e-12)

    def test_dual_sum_resists_catastrophic_cancellation(self) -> None:
        acc = DualSumPair(0.0, 0.0)
        acc = dual_add_scalar(acc, 1e9)
        for _ in range(1000):
            acc = dual_add_scalar(acc, 1e-6)
        acc = dual_add_scalar(acc, -1e9)
        self.assertAlmostEqual(acc.value(), 1e-3, delta=1e-12)

    def test_dual_merge_associativity_across_splits(self) -> None:
        terms = [1e9, 1e-6, 2e-6, -1e9, 3e-6, 4e-6]
        left = DualSumPair(0.0, 0.0)
        for v in terms[:3]:
            left = dual_add_scalar(left, v)
        right = DualSumPair(0.0, 0.0)
        for v in terms[3:]:
            right = dual_add_scalar(right, v)
        merged = dual_merge(left, right)
        self.assertAlmostEqual(merged.value(), 1e-5, delta=1e-13)

    def test_single_micro_full_shuffled_sharded_moments_match(self) -> None:
        recipe = build_default_recipe()
        trays = _make_trays(24, include_pad=True)
        vecs = normalize_tray_batch(trays, recipe).vectors

        full = summarize_merged_moment(accumulate_shard_stats(vecs))
        single = summarize_merged_moment(
            merge_shard_stats([accumulate_shard_stats([v]) for v in vecs])
        )
        micro = summarize_merged_moment(
            merge_shard_stats([accumulate_shard_stats(vecs[i : i + 5]) for i in range(0, len(vecs), 5)])
        )
        rng = random.Random(99)
        shuffled_vecs = list(vecs)
        rng.shuffle(shuffled_vecs)
        shuffled = summarize_merged_moment(accumulate_shard_stats(shuffled_vecs))

        by_shard = partition_by_column_shards(trays)
        sharded = summarize_merged_moment(
            merge_shard_stats(
                [accumulate_shard_stats(normalize_tray_batch(sh, recipe).vectors) for sh in by_shard.values()]
            )
        )

        for candidate in (single, micro, shuffled, sharded):
            self.assertEqual(candidate.active_count, full.active_count)
            self.assertAlmostEqual(candidate.effective_weight, full.effective_weight, delta=1e-12)
            self.assertAlmostEqual(candidate.target_mean, full.target_mean, delta=1e-12)
            self.assertAlmostEqual(candidate.target_variance, full.target_variance, delta=1e-12)
            for a, b in zip(candidate.feature_means, full.feature_means):
                self.assertAlmostEqual(a, b, delta=1e-12)
            for a, b in zip(candidate.feature_variances, full.feature_variances):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_padding_slots_do_not_contaminate_feature_means_or_variances(self) -> None:
        recipe = build_default_recipe()
        mixed = _make_trays(24, include_pad=True)
        active_only = [t for t in mixed if t.active_mask]
        m_mixed = summarize_merged_moment(accumulate_shard_stats(normalize_tray_batch(mixed, recipe).vectors))
        m_active = summarize_merged_moment(accumulate_shard_stats(normalize_tray_batch(active_only, recipe).vectors))
        self.assertEqual(m_mixed.active_count, m_active.active_count)
        self.assertEqual(m_mixed.masked_count, 4)
        for a, b in zip(m_mixed.feature_means, m_active.feature_means):
            self.assertAlmostEqual(a, b, delta=1e-13)
        for a, b in zip(m_mixed.feature_variances, m_active.feature_variances):
            self.assertAlmostEqual(a, b, delta=1e-13)

    def test_mixed_recipe_versions_cannot_be_merged(self) -> None:
        r1 = build_default_recipe("recipe-v1")
        r2 = build_default_recipe("recipe-v2")
        trays = _make_trays(4)
        s1 = accumulate_shard_stats(normalize_tray_batch(trays[:2], r1).vectors)
        s2 = accumulate_shard_stats(normalize_tray_batch(trays[2:], r2).vectors)
        with self.assertRaises(ValueError):
            merge_shard_stats([s1, s2])

    def test_empty_shard_merge_is_identity(self) -> None:
        recipe = build_default_recipe()
        trays = _make_trays(6)
        s_nonempty = accumulate_shard_stats(normalize_tray_batch(trays, recipe).vectors)
        s_empty = accumulate_shard_stats(())
        merged = summarize_merged_moment(merge_shard_stats([s_empty, s_nonempty]))
        direct = summarize_merged_moment(s_nonempty)
        self.assertEqual(merged.active_count, direct.active_count)
        self.assertAlmostEqual(merged.target_mean, direct.target_mean, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
