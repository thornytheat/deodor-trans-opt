"""Integration tests for shard revocation replay recovery, recipe pinning, idempotency, and budgets."""

from __future__ import annotations

import time
import tracemalloc
import unittest

from deodor_trans_opt.isomer_accum import default_model_parameters
from deodor_trans_opt.lipid_reconcile.service import generate_synthetic_trays
from deodor_trans_opt.pipeline import DeodorPipeline
from deodor_trans_opt.sparge_norm import build_default_recipe


def _trays(seed: int, shard_id: str, count: int = 12) -> list[dict]:
    trays = [item.to_dict() for item in generate_synthetic_trays(count=count, seed=seed)]
    for item in trays:
        item["shard_id"] = shard_id
    return trays


class TestShardRevocationRecovery(unittest.TestCase):
    def test_recovery_matches_clean_rerun_that_never_saw_faulty_shard(self) -> None:
        reference = DeodorPipeline(":memory:")
        try:
            reference.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            reference.submit_batch("grp", _trays(3, "sh-after"), "k3", expected_revision=1)
            expected = reference.store.latest_checkpoint("grp")
        finally:
            reference.close()

        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "sh-leak"), "k2", expected_revision=1)
            pipeline.submit_batch("grp", _trays(3, "sh-after"), "k3", expected_revision=2)
            response = pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")

            recovered = pipeline.store.latest_checkpoint("grp")
            assert recovered is not None and expected is not None
            self.assertEqual(recovered.params.recipe_version, expected.params.recipe_version)
            self.assertEqual(recovered.params.bias, expected.params.bias)
            self.assertEqual(recovered.params.weights, expected.params.weights)
            self.assertEqual(recovered.params.step_count, expected.params.step_count)
            self.assertEqual(recovered.effective_weight, expected.effective_weight)
            self.assertEqual(recovered.tray_count, expected.tray_count)

            replayed = [item["idempotency_key"] for item in response["replayed_batches"]]
            self.assertEqual(replayed, ["k2", "k3"])
            for item in response["replayed_batches"]:
                self.assertTrue(item["reconcile"]["weight_conserved"])
                self.assertIn("sh-leak", item["excluded_shard_ids"])
        finally:
            pipeline.close()

    def test_clean_batches_before_fault_remain_active_and_keep_their_results(self) -> None:
        pipeline = DeodorPipeline(":memory:")
        try:
            first = pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "sh-leak"), "k2", expected_revision=1)
            pipeline.submit_batch("grp", _trays(3, "sh-after"), "k3", expected_revision=2)
            pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")

            rows = {item.idempotency_key: item for item in pipeline.store.list_checkpoints("grp", limit=50)}
            self.assertEqual(rows["k1"].status, "ACTIVE")
            self.assertEqual(rows["k1"].checkpoint_id, first["checkpoint"]["checkpoint_id"])
            self.assertEqual(rows["k2"].status, "ROLLED_BACK")
            self.assertEqual(rows["k3"].status, "ROLLED_BACK")
            replay_keys = [item.idempotency_key for item in pipeline.store.list_checkpoints("grp", limit=50)]
            self.assertTrue(any(key.startswith("k2#replay-") for key in replay_keys))
            self.assertTrue(any(key.startswith("k3#replay-") for key in replay_keys))
        finally:
            pipeline.close()

    def test_revocation_retry_returns_same_receipt_and_runs_once(self) -> None:
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "sh-leak"), "k2", expected_revision=1)
            first = pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")
            checkpoint_count = len(pipeline.store.list_checkpoints("grp", limit=200))

            retry = pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")
            self.assertEqual(retry["revocation_id"], first["revocation_id"])
            self.assertEqual(retry["restored_checkpoint_id"], first["restored_checkpoint_id"])
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["replayed_batches"], [])
            self.assertEqual(pipeline.store.health_snapshot().revocation_count, 1)
            self.assertEqual(len(pipeline.store.list_checkpoints("grp", limit=200)), checkpoint_count)
        finally:
            pipeline.close()

    def test_first_batch_revocation_pins_baseline_to_that_batch_recipe(self) -> None:
        flax = build_default_recipe("recipe-2026.05-flax")
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.register_recipe_version(flax)
            pipeline.submit_batch(
                "grp", _trays(5, "sh-dirty"), "kf",
                recipe_version="recipe-2026.05-flax", expected_revision=0,
            )
            response = pipeline.revoke_shard("grp", "sh-dirty", "faulty_startup")
            latest = pipeline.store.latest_checkpoint("grp")
            assert latest is not None
            self.assertEqual(latest.recipe_version, "recipe-2026.05-flax")
            baseline = default_model_parameters("recipe-2026.05-flax")
            self.assertEqual(latest.params.bias, baseline.bias)
            self.assertEqual(latest.params.weights, baseline.weights)
            self.assertEqual(response["replayed_batches"][0]["recipe_version"], "recipe-2026.05-flax")
            # must not silently downgrade to the service standard recipe
            self.assertNotEqual(latest.recipe_version, pipeline.default_recipe.recipe_version)
        finally:
            pipeline.close()

    def test_continuation_batches_keep_their_own_recipe_and_reset_behavior(self) -> None:
        flax = build_default_recipe("recipe-2026.05-flax")
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.register_recipe_version(flax)
            pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1",
                                  recipe_version="recipe-2026.04-std", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "sh-leak"), "k2",
                                  recipe_version="recipe-2026.04-std", expected_revision=1)
            pipeline.submit_batch("grp", _trays(3, "sh-flax"), "k3",
                                  recipe_version="recipe-2026.05-flax", expected_revision=2)
            response = pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")

            by_key = {item["idempotency_key"]: item for item in response["replayed_batches"]}
            self.assertEqual(by_key["k2"]["recipe_version"], "recipe-2026.04-std")
            self.assertEqual(by_key["k3"]["recipe_version"], "recipe-2026.05-flax")
            self.assertFalse(by_key["k2"]["version_reset_applied"])
            self.assertTrue(by_key["k3"]["version_reset_applied"])
            latest = pipeline.store.latest_checkpoint("grp")
            assert latest is not None
            self.assertEqual(latest.recipe_version, "recipe-2026.05-flax")
        finally:
            pipeline.close()

    def test_new_submissions_after_recovery_exclude_revoked_shards(self) -> None:
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "sh-leak"), "k2", expected_revision=1)
            pipeline.revoke_shard("grp", "sh-leak", "vacuum_seal_leak")
            current_rev = pipeline.store.latest_checkpoint("grp").revision_no

            mixed = _trays(7, "sh-leak") + _trays(8, "sh-fresh")
            for offset, item in enumerate(mixed):
                item["seq_no"] = 10_000 + offset
            after = pipeline.submit_batch("grp", mixed, "k4", expected_revision=current_rev)
            shard_ids = {sid for sid in after["checkpoint"]["shard_ids"]}
            self.assertNotIn("sh-leak", shard_ids)
            self.assertIn("sh-fresh", shard_ids)
        finally:
            pipeline.close()

    def test_revoking_unknown_shard_raises_key_error(self) -> None:
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.submit_batch("grp", _trays(1, "sh-good"), "k1", expected_revision=0)
            with self.assertRaises(KeyError):
                pipeline.revoke_shard("grp", "sh-missing", "probe")
        finally:
            pipeline.close()

    def test_sequential_revocations_anchor_at_recovered_baseline(self) -> None:
        pipeline = DeodorPipeline(":memory:")
        try:
            pipeline.submit_batch("grp", _trays(1, "s1"), "k1", expected_revision=0)
            pipeline.submit_batch("grp", _trays(2, "s2"), "k2", expected_revision=1)
            pipeline.submit_batch("grp", _trays(3, "s3"), "k3", expected_revision=2)
            pipeline.submit_batch("grp", _trays(4, "s4"), "k4", expected_revision=3)

            first = pipeline.revoke_shard("grp", "s2", "leak-1")
            self.assertEqual([item["idempotency_key"] for item in first["replayed_batches"]], ["k2", "k3", "k4"])
            second = pipeline.revoke_shard("grp", "s3", "leak-2")
            # second recovery starts at the current recovered baseline and replays only from k3
            self.assertEqual([item["idempotency_key"] for item in second["replayed_batches"]], ["k3", "k4"])
            for item in second["replayed_batches"]:
                self.assertEqual(set(item["excluded_shard_ids"]), {"s2", "s3"})

            reference = DeodorPipeline(":memory:")
            try:
                reference.submit_batch("grp", _trays(1, "s1"), "k1", expected_revision=0)
                reference.submit_batch("grp", _trays(4, "s4"), "k4", expected_revision=1)
                expected = reference.store.latest_checkpoint("grp")
            finally:
                reference.close()

            recovered = pipeline.store.latest_checkpoint("grp")
            assert recovered is not None and expected is not None
            self.assertEqual(recovered.params.bias, expected.params.bias)
            self.assertEqual(recovered.params.weights, expected.params.weights)
            self.assertEqual(recovered.params.step_count, expected.params.step_count)
            self.assertEqual(pipeline.store.health_snapshot().revocation_count, 2)
        finally:
            pipeline.close()

    def test_multi_column_recovery_stays_within_twice_clean_rerun_budget(self) -> None:
        groups, batches = 4, 6

        def build(pipeline: DeodorPipeline, clean_only: bool) -> None:
            seed = 500
            for group_idx in range(groups):
                group = f"line-{group_idx}"
                rev = 0
                for batch_idx in range(batches):
                    shard = f"sh-{group_idx}-{batch_idx}"
                    if clean_only and batch_idx == 2:
                        seed += 1
                        continue
                    pipeline.submit_batch(group, _trays(seed, shard, count=24), f"k-{group_idx}-{batch_idx}",
                                          expected_revision=rev)
                    rev += 1
                    seed += 1

        clean = DeodorPipeline(":memory:")
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            build(clean, clean_only=True)
            clean_ms = (time.perf_counter() - t0) * 1000.0
            _, clean_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        finally:
            clean.close()

        dirty = DeodorPipeline(":memory:")
        try:
            build(dirty, clean_only=False)
            tracemalloc.start()
            t0 = time.perf_counter()
            for group_idx in range(groups):
                dirty.revoke_shard(f"line-{group_idx}", f"sh-{group_idx}-2", "vacuum_seal_leak")
            recovery_ms = (time.perf_counter() - t0) * 1000.0
            _, recovery_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        finally:
            dirty.close()

        self.assertLessEqual(recovery_ms, 2.0 * clean_ms)
        self.assertLessEqual(recovery_peak, 2.0 * clean_peak)


if __name__ == "__main__":
    unittest.main()
