"""Unit tests for isomer_accum version-locked micro-batch gradient accumulation."""

from __future__ import annotations

import unittest

from deodor_trans_opt.isomer_accum import (
    IsomerGradientAccumulator,
    ModelParameters,
    OptimizerConfig,
    default_model_parameters,
    merge_accumulators,
    predict_suppression_rate,
)
from deodor_trans_opt.sparge_norm import build_default_recipe, normalize_tray_batch
from deodor_trans_opt.tray_capture import TrayTelemetry


def _build_vectors(count: int, recipe_version: str = "recipe-v1", with_padding: bool = False):
    recipe = build_default_recipe(recipe_version)
    trays = []
    for idx in range(count):
        is_pad = with_padding and idx % 4 == 3
        trays.append(
            TrayTelemetry(
                column_id=f"COL-{idx % 2}",
                tray_level=(idx % 6) + 1,
                sample_epoch_ms=1712700000000 + idx * 1000,
                seq_no=idx,
                oil_grade="rapeseed_std",
                tray_state="PADDING" if is_pad else "ACTIVE",
                oil_temp_c=0.0 if is_pad else 220.0 + idx * 1.3,
                vacuum_mbar=0.0 if is_pad else 2.0 + (idx % 3) * 0.4,
                sparge_steam_pct=0.0 if is_pad else 1.2 + (idx % 4) * 0.25,
                residence_min=0.0 if is_pad else 45.0 + (idx % 5) * 4.0,
                linolenic_pct=0.0 if is_pad else 4.8 + (idx % 3) * 0.7,
                observed_suppression=0.0 if is_pad else 0.78 - idx * 0.008,
                shard_id=f"shard-{idx % 2}",
                active_mask=not is_pad,
            )
        )
    return normalize_tray_batch(trays, recipe).vectors


class TestIsomerAccum(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        vecs = _build_vectors(16, "recipe-v1")
        base = default_model_parameters("recipe-v1")
        cfg = OptimizerConfig(base_lr=0.1, l1_penalty=0.002, l2_penalty=0.01)

        acc_full = IsomerGradientAccumulator(params=base, config=cfg)
        acc_full.accumulate_micro_batch(vecs)
        r_full = acc_full.apply_step()

        acc_micro = IsomerGradientAccumulator(params=base, config=cfg)
        for i in range(0, len(vecs), 4):
            acc_micro.accumulate_micro_batch(vecs[i : i + 4])
        r_micro = acc_micro.apply_step()

        self.assertAlmostEqual(r_full.updated_params.bias, r_micro.updated_params.bias, delta=1e-13)
        for a, b in zip(r_full.updated_params.weights, r_micro.updated_params.weights):
            self.assertAlmostEqual(a, b, delta=1e-13)

    def test_recipe_version_change_flushes_stale_gradient_state(self) -> None:
        v1_vecs = _build_vectors(8, "recipe-v1")
        v2_vecs = _build_vectors(6, "recipe-v2")
        cfg = OptimizerConfig()

        acc_switched = IsomerGradientAccumulator(params=default_model_parameters("recipe-v1"), config=cfg)
        acc_switched.accumulate_micro_batch(v1_vecs)
        self.assertEqual(acc_switched.snapshot().active_count, 8)

        rcpt = acc_switched.accumulate_micro_batch(v2_vecs)
        self.assertTrue(rcpt.reset_triggered)
        self.assertEqual(rcpt.reset_reason, "recipe_version_changed")
        self.assertEqual(acc_switched.locked_recipe_version, "recipe-v2")
        self.assertEqual(acc_switched.snapshot().active_count, 6)
        self.assertEqual(acc_switched.snapshot().micro_batches, 1)
        self.assertEqual(acc_switched.snapshot().version_resets, 1)

        # Must match a fresh accumulator initialized directly on recipe-v2.
        acc_fresh = IsomerGradientAccumulator(params=default_model_parameters("recipe-v2"), config=cfg)
        acc_fresh.accumulate_micro_batch(v2_vecs)
        u_switched = acc_switched.apply_step().updated_params
        u_fresh = acc_fresh.apply_step().updated_params
        self.assertAlmostEqual(u_switched.bias, u_fresh.bias, delta=1e-14)
        for a, b in zip(u_switched.weights, u_fresh.weights):
            self.assertAlmostEqual(a, b, delta=1e-14)

    def test_padding_trays_do_not_dilute_gradient_denominator(self) -> None:
        mixed = _build_vectors(16, "recipe-v1", with_padding=True)
        active = [v for v in mixed if v.active_mask]
        base = default_model_parameters("recipe-v1")

        a1 = IsomerGradientAccumulator(params=base)
        a1.accumulate_micro_batch(mixed)
        r1 = a1.apply_step()

        a2 = IsomerGradientAccumulator(params=base)
        a2.accumulate_micro_batch(active)
        r2 = a2.apply_step()

        self.assertEqual(r1.active_trays, r2.active_trays)
        self.assertAlmostEqual(r1.effective_weight, r2.effective_weight, delta=1e-13)
        self.assertAlmostEqual(r1.updated_params.bias, r2.updated_params.bias, delta=1e-13)

    def test_step_decay_reduces_learning_rate_monotonically(self) -> None:
        vecs = _build_vectors(8, "recipe-v1")
        acc = IsomerGradientAccumulator(
            params=default_model_parameters("recipe-v1"),
            config=OptimizerConfig(base_lr=0.1, step_decay=0.25),
        )
        acc.accumulate_micro_batch(vecs)
        r1 = acc.apply_step()
        acc.accumulate_micro_batch(vecs)
        r2 = acc.apply_step()
        self.assertAlmostEqual(r1.learning_rate, 0.1, places=12)
        self.assertAlmostEqual(r2.learning_rate, 0.08, places=12)
        self.assertEqual(r2.step_index, 2)

    def test_merge_shard_accumulators_matches_combined_batch(self) -> None:
        vecs = _build_vectors(12, "recipe-v1")
        base = default_model_parameters("recipe-v1")
        cfg = OptimizerConfig()

        s1 = IsomerGradientAccumulator(params=base, config=cfg)
        s1.accumulate_micro_batch(vecs[:5])
        s2 = IsomerGradientAccumulator(params=base, config=cfg)
        s2.accumulate_micro_batch(vecs[5:])
        merged = merge_accumulators(base, [s1.snapshot(), s2.snapshot()], config=cfg)
        r_merged = merged.apply_step()

        direct = IsomerGradientAccumulator(params=base, config=cfg)
        direct.accumulate_micro_batch(vecs)
        r_direct = direct.apply_step()

        self.assertAlmostEqual(r_merged.updated_params.bias, r_direct.updated_params.bias, delta=1e-13)
        for a, b in zip(r_merged.updated_params.weights, r_direct.updated_params.weights):
            self.assertAlmostEqual(a, b, delta=1e-13)

    def test_absorbing_mismatched_version_snapshot_raises(self) -> None:
        v1 = _build_vectors(4, "recipe-v1")
        v2 = _build_vectors(4, "recipe-v2")
        a1 = IsomerGradientAccumulator(params=default_model_parameters("recipe-v1"))
        a1.accumulate_micro_batch(v1)
        a2 = IsomerGradientAccumulator(params=default_model_parameters("recipe-v2"))
        a2.accumulate_micro_batch(v2)
        with self.assertRaises(ValueError):
            a1.absorb_snapshot(a2.snapshot())

    def test_predict_suppression_rate_is_clamped_to_unit_interval(self) -> None:
        p = ModelParameters("recipe-v1", 2.0, (0.5, 0.5, 0.5, 0.5, 0.5, 0.5), step_count=0)
        self.assertEqual(predict_suppression_rate(p, (5.0, 5.0, 5.0, 5.0, 5.0, 5.0)), 1.0)
        p_low = ModelParameters("recipe-v1", -2.0, (-0.5, -0.5, -0.5, -0.5, -0.5, -0.5), step_count=0)
        self.assertEqual(predict_suppression_rate(p_low, (5.0, 5.0, 5.0, 5.0, 5.0, 5.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
