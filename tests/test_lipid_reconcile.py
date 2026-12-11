"""Unit tests for lipid_reconcile error reconciliation, five-mode replay, fault suite, and benchmarks."""

from __future__ import annotations

import unittest

from deodor_trans_opt.isomer_accum import (
    IsomerGradientAccumulator,
    default_model_parameters,
)
from deodor_trans_opt.lipid_reconcile import (
    generate_synthetic_trays,
    reconcile_suppression_batch,
    run_benchmark,
    run_fault_replay,
    verify_five_mode_equivalence,
)
from deodor_trans_opt.sparge_norm import build_default_recipe, normalize_tray_batch
from deodor_trans_opt.vacuum_arbiter import arbitrate_batch, build_default_arbiter_policy


class TestLipidReconcile(unittest.TestCase):
    def test_five_mode_equivalence_passes_within_strict_tolerance(self) -> None:
        trays = generate_synthetic_trays(count=36, seed=1404, include_padding=True)
        result = verify_five_mode_equivalence(trays, micro_batch_size=5, tolerance=1e-10)
        self.assertTrue(result.equivalent)
        self.assertEqual(len(result.modes_checked), 5)
        self.assertLessEqual(result.max_weight_delta, 1e-10)
        self.assertLessEqual(result.max_bias_delta, 1e-10)
        self.assertLessEqual(result.max_moment_delta, 1e-10)
        self.assertLessEqual(result.effective_weight_delta, 1e-11)

    def test_reconcile_reports_error_reduction_and_weight_conservation(self) -> None:
        trays = generate_synthetic_trays(count=32, seed=99, include_padding=True)
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        norm = normalize_tray_batch(trays, recipe)
        arb = arbitrate_batch(norm.vectors, policy, apply_shard_penalty=False)
        pre = default_model_parameters(recipe.recipe_version)

        acc = IsomerGradientAccumulator(params=pre)
        acc.accumulate_micro_batch(norm.vectors, arb.weight_map())
        receipt = acc.apply_step()

        report = reconcile_suppression_batch(
            norm.vectors,
            arb.weight_map(),
            pre_params=pre,
            post_params=receipt.updated_params,
            expected_effective_weight=receipt.effective_weight,
        )
        self.assertTrue(report.weight_conserved)
        self.assertGreater(report.active_trays, 0)
        self.assertLessEqual(report.post_rmse, report.pre_rmse + 1e-6)

    def test_reconcile_handles_zero_active_weight_cleanly(self) -> None:
        trays = generate_synthetic_trays(count=6, seed=7, include_padding=False)
        recipe = build_default_recipe()
        norm = normalize_tray_batch(trays, recipe)
        zero_weights = {v.canonical_key: 0.0 for v in norm.vectors}
        pre = default_model_parameters(recipe.recipe_version)
        report = reconcile_suppression_batch(norm.vectors, zero_weights, pre, pre, expected_effective_weight=0.0)
        self.assertEqual(report.active_trays, 0)
        self.assertEqual(report.effective_weight, 0.0)
        self.assertTrue(report.weight_conserved)

    def test_fault_replay_all_nine_scenarios_pass(self) -> None:
        summary = run_fault_replay()
        self.assertTrue(summary.all_passed)
        self.assertEqual(summary.total_scenarios, 9)
        self.assertEqual(summary.passed_scenarios, 9)

    def test_benchmark_reports_throughput_p95_and_peak_kb(self) -> None:
        metrics = run_benchmark(tray_count=180, batch_cap=12)
        self.assertEqual(metrics.trays_total, 180)
        self.assertGreater(metrics.active_trays, 0)
        self.assertGreater(metrics.trays_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)

    def test_synthetic_generator_is_deterministic_with_seed(self) -> None:
        t1 = generate_synthetic_trays(count=20, seed=555)
        t2 = generate_synthetic_trays(count=20, seed=555)
        self.assertEqual(t1, t2)


if __name__ == "__main__":
    unittest.main()
