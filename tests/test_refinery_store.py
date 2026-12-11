"""Unit tests for refinery_store SQLite WAL persistence, idempotency, locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from deodor_trans_opt.isomer_accum import ModelParameters, default_model_parameters
from deodor_trans_opt.refinery_store import (
    RefineryStore,
    ShardCommitEntry,
    StoreConflictError,
)


class TestRefineryStore(unittest.TestCase):
    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "deodor_wal.sqlite3"
            store = RefineryStore(db_file)
            try:
                health = store.health_snapshot()
                self.assertEqual(health.journal_mode, "wal")
                self.assertEqual(health.checkpoint_count, 0)
            finally:
                store.close()

    def test_recipe_version_upsert_and_retrieval(self) -> None:
        store = RefineryStore(":memory:")
        try:
            centers = {"oil_temp_c": 225.0}
            scales = {"oil_temp_c": 15.0}
            store.upsert_recipe_version("recipe-a", centers, scales, {"lot": "L1"})
            store.upsert_recipe_version("recipe-a", {"oil_temp_c": 230.0}, scales, {"lot": "L2"})
            loaded = store.get_recipe_version("recipe-a")
            assert loaded is not None
            self.assertEqual(loaded.centers["oil_temp_c"], 230.0)
            self.assertEqual(loaded.metadata["lot"], "L2")
            self.assertEqual(len(store.list_recipe_versions()), 1)
        finally:
            store.close()

    def test_idempotent_commit_replays_without_advancing_revision(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p1 = default_model_parameters("recipe-v1")
            first = store.commit_checkpoint(
                "line-1", "recipe-v1", "key-001", 0, p1, 12.0, 12, "dig-a",
                [ShardCommitEntry("sh-1", 12, 12.0)],
            )
            second = store.commit_checkpoint(
                "line-1", "recipe-v1", "key-001", 0, p1, 12.0, 12, "dig-a",
                [ShardCommitEntry("sh-1", 12, 12.0)],
            )
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(second.idempotent_replay)
            self.assertEqual(first.checkpoint.checkpoint_id, second.checkpoint.checkpoint_id)
            self.assertEqual(second.checkpoint.revision_no, 1)
        finally:
            store.close()

    def test_optimistic_lock_raises_conflict_on_stale_revision(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p1 = default_model_parameters("recipe-v1")
            store.commit_checkpoint("line-1", "recipe-v1", "key-001", 0, p1, 10.0, 10, "dig-1")
            with self.assertRaises(StoreConflictError) as ctx:
                store.commit_checkpoint("line-1", "recipe-v1", "key-002", 0, p1, 10.0, 10, "dig-2")
            self.assertEqual(ctx.exception.expected_revision, 0)
            self.assertEqual(ctx.exception.actual_revision, 1)
        finally:
            store.close()

    def test_revoke_shard_rolls_back_to_clean_parent_checkpoint(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p1 = ModelParameters("recipe-v1", 0.80, (-0.08, -0.04, 0.05, -0.05, -0.06, -0.07), step_count=1)
            p2 = ModelParameters("recipe-v1", 0.71, (-0.12, -0.09, 0.02, -0.08, -0.09, -0.10), step_count=2)
            c1 = store.commit_checkpoint(
                "line-east", "recipe-v1", "idem-1", 0, p1, 10.0, 10, "dig-clean",
                [ShardCommitEntry("shard-clean", 10, 10.0)],
            ).checkpoint
            c2 = store.commit_checkpoint(
                "line-east", "recipe-v1", "idem-2", 1, p2, 8.0, 8, "dig-bad",
                [ShardCommitEntry("shard-leak", 8, 8.0)],
            ).checkpoint

            rev = store.revoke_shard("line-east", "shard-leak", "late_vacuum_seal_leak", default_model_parameters("recipe-v1"))
            self.assertEqual(rev.rolled_back_checkpoint_id, c2.checkpoint_id)
            self.assertEqual(rev.restored_revision_no, 3)

            latest = store.latest_checkpoint("line-east")
            assert latest is not None
            self.assertEqual(latest.status, "RESTORED")
            self.assertEqual(latest.parent_checkpoint_id, c1.checkpoint_id)
            self.assertAlmostEqual(latest.params.bias, p1.bias, places=12)
            self.assertEqual(latest.params.weights, p1.weights)
        finally:
            store.close()

    def test_revoke_shard_is_idempotent_and_applies_only_once(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p1 = ModelParameters("recipe-v1", 0.80, (-0.08, -0.04, 0.05, -0.05, -0.06, -0.07), step_count=1)
            p2 = ModelParameters("recipe-v1", 0.71, (-0.12, -0.09, 0.02, -0.08, -0.09, -0.10), step_count=2)
            store.commit_checkpoint(
                "line-east", "recipe-v1", "idem-1", 0, p1, 10.0, 10, "dig-clean",
                [ShardCommitEntry("shard-clean", 10, 10.0)],
            )
            store.commit_checkpoint(
                "line-east", "recipe-v1", "idem-2", 1, p2, 8.0, 8, "dig-bad",
                [ShardCommitEntry("shard-leak", 8, 8.0)],
            )
            first = store.revoke_shard("line-east", "shard-leak", "leak", default_model_parameters("recipe-v1"))
            retry = store.revoke_shard("line-east", "shard-leak", "leak", default_model_parameters("recipe-v1"))
            self.assertEqual(retry.revocation_id, first.revocation_id)
            self.assertEqual(retry.restored_checkpoint_id, first.restored_checkpoint_id)
            self.assertEqual(store.health_snapshot().revocation_count, 1)
            self.assertEqual(store.active_revocation("line-east", "shard-leak").revocation_id, first.revocation_id)
            self.assertIsNone(store.active_revocation("line-east", "shard-other"))
        finally:
            store.close()

    def test_revocation_recovery_plan_scopes_affected_batches(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p = default_model_parameters("recipe-v1")
            store.commit_checkpoint(
                "grp", "recipe-v1", "k-1", 0, p, 4.0, 4, "d1",
                [ShardCommitEntry("sh-clean", 4, 4.0)],
            )
            store.commit_checkpoint(
                "grp", "recipe-v1", "k-2", 1, p, 4.0, 4, "d2",
                [ShardCommitEntry("sh-leak", 4, 4.0)],
            )
            store.commit_checkpoint(
                "grp", "recipe-v1", "k-3", 2, p, 4.0, 4, "d3",
                [ShardCommitEntry("sh-after", 4, 4.0)],
            )
            for key, payload in (("k-1", {"trays": []}), ("k-2", {"trays": []}), ("k-3", {"trays": []})):
                store.save_batch_submission("grp", "recipe-v1", key, payload)
            plan = store.plan_revocation_recovery("grp", "sh-leak")
            assert plan is not None
            self.assertFalse(plan.idempotent_replay)
            self.assertEqual(plan.tainted_checkpoint.idempotency_key, "k-2")
            self.assertEqual(plan.clean_ancestor.idempotency_key, "k-1")
            self.assertEqual([b.idempotency_key for b in plan.affected_batches], ["k-2", "k-3"])
            # planning must not mutate state
            self.assertEqual(store.health_snapshot().revocation_count, 0)
            self.assertIsNone(store.plan_revocation_recovery("grp", "sh-unknown"))
        finally:
            store.close()

    def test_batch_submissions_are_persisted_and_listed_in_order(self) -> None:
        store = RefineryStore(":memory:")
        try:
            store.save_batch_submission("grp", "recipe-v1", "k-1", {"trays": [1]})
            # duplicate key returns the stored record without inserting a second row
            again = store.save_batch_submission("grp", "recipe-v1", "k-1", {"trays": [2]})
            self.assertEqual(again.request_payload, {"trays": [1]})
            store.save_batch_submission("grp", "recipe-v2", "k-2", {"trays": [3]})
            batches = store.list_batch_submissions("grp")
            self.assertEqual([b.idempotency_key for b in batches], ["k-1", "k-2"])
            self.assertEqual([b.sequence_no for b in batches], [1, 2])
            self.assertEqual(store.get_batch_submission("k-2").recipe_version, "recipe-v2")
        finally:
            store.close()

    def test_revoke_first_commit_falls_back_to_baseline_parameters(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p_dirty = ModelParameters("recipe-v1", 0.55, (-0.2, -0.1, 0.0, -0.1, -0.1, -0.1), step_count=1)
            fallback = default_model_parameters("recipe-v1")
            store.commit_checkpoint(
                "line-new", "recipe-v1", "idem-first", 0, p_dirty, 5.0, 5, "dig-dirty",
                [ShardCommitEntry("shard-dirty", 5, 5.0)],
            )
            store.revoke_shard("line-new", "shard-dirty", "faulty_startup", fallback)
            latest = store.latest_checkpoint("line-new")
            assert latest is not None
            self.assertEqual(latest.params.bias, fallback.bias)
            self.assertEqual(latest.params.weights, fallback.weights)
        finally:
            store.close()

    def test_revoke_missing_shard_raises_key_error_and_list_filters_work(self) -> None:
        store = RefineryStore(":memory:")
        try:
            p = default_model_parameters("recipe-v1")
            store.commit_checkpoint("grp-a", "recipe-v1", "k1", 0, p, 4.0, 4, "d1")
            store.commit_checkpoint("grp-b", "recipe-v2", "k2", 0, default_model_parameters("recipe-v2"), 4.0, 4, "d2")
            self.assertEqual(len(store.list_checkpoints(column_group="grp-a")), 1)
            self.assertEqual(len(store.list_checkpoints(recipe_version="recipe-v2")), 1)
            with self.assertRaises(KeyError):
                store.revoke_shard("grp-a", "nonexistent-shard", "test", p)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
