"""End-to-end orchestration pipeline combining capture, scaling, arbitration, merge, accum, and store."""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

from deodor_trans_opt.column_merge import accumulate_shard_stats, merge_shard_stats, summarize_merged_moment
from deodor_trans_opt.isomer_accum import IsomerGradientAccumulator, OptimizerConfig, default_model_parameters
from deodor_trans_opt.lipid_reconcile import generate_synthetic_trays, reconcile_suppression_batch, verify_five_mode_equivalence
from deodor_trans_opt.refinery_store import (
    RefineryStore,
    RevocationRecord,
    ShardCommitEntry,
)
from deodor_trans_opt.sparge_norm import FEATURE_ORDER, NormRecipeVersion, build_default_recipe, normalize_tray_batch, scale_recipe_from_spec
from deodor_trans_opt.tray_capture import TrayTelemetry, TrayWindowSpec, capture_window_trays
from deodor_trans_opt.vacuum_arbiter import ArbiterPolicy, arbitrate_batch, build_default_arbiter_policy, policy_from_grade_config


def _locate_config_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "config").is_dir():
            return parent / "config"
    return None


def load_default_configs() -> tuple[NormRecipeVersion, ArbiterPolicy, OptimizerConfig]:
    """Load default column_spec.json and oil_grades.json if present, else fallback to defaults."""
    cfg_dir = _locate_config_dir()
    recipe, policy, opt_cfg = build_default_recipe(), build_default_arbiter_policy(), OptimizerConfig()
    if cfg_dir is not None:
        col_spec_path = cfg_dir / "column_spec.json"
        if col_spec_path.is_file():
            col_spec = json.loads(col_spec_path.read_text(encoding="utf-8"))
            recipe = scale_recipe_from_spec(col_spec)
            opt_raw = col_spec.get("optimizer") or {}
            opt_cfg = OptimizerConfig(
                base_lr=float(opt_raw.get("base_lr", opt_cfg.base_lr)),
                step_decay=float(opt_raw.get("step_decay", opt_cfg.step_decay)),
                l1_penalty=float(opt_raw.get("l1_penalty", opt_cfg.l1_penalty)),
                l2_penalty=float(opt_raw.get("l2_penalty", opt_cfg.l2_penalty)),
                hinge_margin=float(opt_raw.get("hinge_margin", opt_cfg.hinge_margin)),
                grad_clip_norm=float(opt_raw.get("grad_clip_norm", opt_cfg.grad_clip_norm)),
            )
        grades_path = cfg_dir / "oil_grades.json"
        if grades_path.is_file():
            policy = policy_from_grade_config(json.loads(grades_path.read_text(encoding="utf-8")))
    return (recipe, policy, opt_cfg)


class DeodorPipeline:
    """Stateful refinery pipeline coordinating micro-batch alignment and SQLite WAL persistence."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        default_recipe: NormRecipeVersion | None = None,
        arbiter_policy: ArbiterPolicy | None = None,
        optimizer_config: OptimizerConfig | None = None,
    ) -> None:
        cfg_recipe, cfg_policy, cfg_opt = load_default_configs()
        self.default_recipe = default_recipe or cfg_recipe
        self.arbiter_policy = arbiter_policy or cfg_policy
        self.optimizer_config = optimizer_config or cfg_opt
        self.store = RefineryStore(db_path)
        self.register_recipe_version(self.default_recipe)

    def close(self) -> None:
        self.store.close()

    def register_recipe_version(self, recipe: NormRecipeVersion) -> dict[str, Any]:
        return self.store.upsert_recipe_version(recipe.recipe_version, recipe.centers, recipe.scales, recipe.metadata).to_dict()

    def resolve_recipe(self, recipe_version: str | None) -> NormRecipeVersion:
        target = (recipe_version or self.default_recipe.recipe_version).strip()
        stored = self.store.get_recipe_version(target)
        if stored is not None:
            return NormRecipeVersion(stored.recipe_version, stored.centers, stored.scales, metadata=stored.metadata)
        return self.default_recipe if target == self.default_recipe.recipe_version else build_default_recipe(target)

    def submit_batch(
        self,
        column_group: str,
        raw_trays: Iterable[Mapping[str, Any] | TrayTelemetry],
        idempotency_key: str,
        recipe_version: str | None = None,
        expected_revision: int | None = None,
        window_start_ms: int | None = None,
        window_end_ms: int | None = None,
        micro_batch_size: int = 8,
        apply_shard_penalty: bool = True,
    ) -> dict[str, Any]:
        """Run full capture->norm->arbiter->merge->accum->store->reconcile workflow."""
        if not column_group.strip() or not idempotency_key.strip():
            raise ValueError("column_group and idempotency_key are required")

        tray_payload = [self._tray_to_payload(item) for item in raw_trays]
        request_payload = {
            "column_group": column_group,
            "recipe_version": recipe_version,
            "idempotency_key": idempotency_key,
            "expected_revision": expected_revision,
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "micro_batch_size": micro_batch_size,
            "apply_shard_penalty": apply_shard_penalty,
            "trays": tray_payload,
        }
        return self._process_and_commit(column_group, request_payload)

    @staticmethod
    def _tray_to_payload(item: Mapping[str, Any] | TrayTelemetry) -> dict[str, Any]:
        if isinstance(item, TrayTelemetry):
            return item.to_dict()
        return dict(item)

    def _process_and_commit(
        self,
        column_group: str,
        request_payload: Mapping[str, Any],
        idempotency_key_override: str | None = None,
        persist_submission: bool = True,
        extra_excluded_shards: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Execute one submission request, optionally persisting its payload for later clean replay."""
        idempotency_key = str(idempotency_key_override or request_payload["idempotency_key"]).strip()
        recipe_version = request_payload.get("recipe_version")
        recipe = self.resolve_recipe(recipe_version)
        micro_batch_size = int(request_payload.get("micro_batch_size", 8))
        apply_shard_penalty = bool(request_payload.get("apply_shard_penalty", True))
        expected_revision = request_payload.get("expected_revision")
        raw_trays = list(request_payload.get("trays") or ())

        stored_request = {
            "column_group": column_group,
            "recipe_version": recipe.recipe_version,
            "idempotency_key": idempotency_key,
            "expected_revision": expected_revision,
            "window_start_ms": request_payload.get("window_start_ms"),
            "window_end_ms": request_payload.get("window_end_ms"),
            "micro_batch_size": micro_batch_size,
            "apply_shard_penalty": apply_shard_penalty,
            "trays": copy.deepcopy(raw_trays),
        }
        if persist_submission:
            self.store.save_batch_submission(column_group, recipe.recipe_version, idempotency_key, stored_request)

        excluded_shards = set(self.store.list_revoked_shard_ids(column_group))
        excluded_shards.update(extra_excluded_shards)
        filtered_trays = self._filter_revoked_trays(raw_trays, excluded_shards)

        latest = self.store.latest_checkpoint(column_group)
        if latest is not None and latest.recipe_version == recipe.recipe_version:
            pre_params, version_reset = latest.params, False
        else:
            pre_params, version_reset = default_model_parameters(recipe.recipe_version), latest is not None

        ledger = capture_window_trays(
            filtered_trays,
            TrayWindowSpec(
                stored_request["window_start_ms"], stored_request["window_end_ms"], max(1, micro_batch_size),
            ),
        )
        full_norm = normalize_tray_batch(ledger.trays, recipe)
        arb_result = arbitrate_batch(full_norm.vectors, self.arbiter_policy, apply_shard_penalty=apply_shard_penalty)
        weight_map = arb_result.weight_map()

        acc = IsomerGradientAccumulator(params=pre_params, config=self.optimizer_config)
        vec_by_key = {vec.canonical_key: vec for vec in full_norm.vectors}
        lot_stats, reset_events = [], 0
        for lot in ledger.lots:
            lot_vecs = [vec_by_key[t.canonical_key()] for t in lot.trays if t.canonical_key() in vec_by_key]
            if acc.accumulate_micro_batch(lot_vecs, weight_map).reset_triggered:
                reset_events += 1
            lot_stats.append(accumulate_shard_stats(lot_vecs, weight_map))

        moment = summarize_merged_moment(merge_shard_stats(lot_stats))
        update_receipt = acc.apply_step()
        reconcile = reconcile_suppression_batch(
            full_norm.vectors, weight_map, pre_params, update_receipt.updated_params, update_receipt.effective_weight,
        )

        shard_counts: dict[str, int] = {}
        shard_weights: dict[str, float] = {}
        for vec in full_norm.vectors:
            w = weight_map.get(vec.canonical_key, 0.0) if vec.active_mask else 0.0
            if w > 0.0:
                shard_counts[vec.shard_id] = shard_counts.get(vec.shard_id, 0) + 1
                shard_weights[vec.shard_id] = shard_weights.get(vec.shard_id, 0.0) + w
        shard_entries = [ShardCommitEntry(sid, shard_counts[sid], shard_weights[sid]) for sid in sorted(shard_counts)]

        commit = self.store.commit_checkpoint(
            column_group, recipe.recipe_version, idempotency_key, expected_revision,
            update_receipt.updated_params, update_receipt.effective_weight,
            update_receipt.active_trays, moment.canonical_digest, shard_entries,
            source_idempotency_key=request_payload.get("source_idempotency_key"),
        )
        return {
            "column_group": column_group, "recipe_version": recipe.recipe_version,
            "version_reset_applied": version_reset or (reset_events > 0),
            "idempotent_replay": commit.idempotent_replay, "checkpoint": commit.checkpoint.to_dict(),
            "capture": ledger.to_summary(), "normalization": full_norm.to_summary(),
            "arbitration": arb_result.to_summary(), "moment": moment.to_dict(),
            "update": update_receipt.to_dict(), "reconcile": reconcile.to_dict(),
        }

    @staticmethod
    def _filter_revoked_trays(
        raw_trays: Iterable[Mapping[str, Any] | TrayTelemetry],
        excluded_shards: set[str],
    ) -> list[Mapping[str, Any] | TrayTelemetry]:
        if not excluded_shards:
            return list(raw_trays)
        kept: list[Mapping[str, Any] | TrayTelemetry] = []
        for item in raw_trays:
            shard_id = item.shard_id if isinstance(item, TrayTelemetry) else str(item.get("shard_id", "shard-default"))
            if shard_id not in excluded_shards:
                kept.append(item)
        return kept

    def list_checkpoints(self, column_group: str | None = None, recipe_version: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.store.list_checkpoints(column_group, recipe_version, limit)]

    def revoke_shard(self, column_group: str, shard_id: str, reason: str) -> dict[str, Any]:
        """Revoke a faulty/late shard and recover by replaying every affected batch without it.

        Recovery semantics:
        - only checkpoints at/after the batch that first carried the shard are invalidated;
          clean earlier checkpoints stay untouched;
        - every affected batch is replayed from its original submission payload with the
          revoked shard's trays removed, using the batch's own pinned recipe version, so the
          recovered weights and reconciliation equal a clean rerun that never received the
          faulty shard;
        - revoking the first batch of a column group restores that batch's recipe baseline
          instead of downgrading it to the service-wide standard recipe;
        - retries return the same revocation receipt and never trigger a second recovery.
        """
        prior = self.store.active_revocation(column_group, shard_id)
        if prior is not None:
            return self._build_revocation_response(prior, idempotent_replay=True, replays=())

        plan = self.store.plan_revocation_recovery(column_group, shard_id)
        if plan is None:
            raise KeyError(f"no active committed shard '{shard_id}' in column_group '{column_group}'")

        tainted = plan.tainted_checkpoint
        rev_id = f"rev-{uuid.uuid4().hex[:10]}"
        self.store.mark_checkpoints_rolled_back(column_group, tainted.revision_no)
        revoked_ids = set(plan.revoked_shard_ids) | {shard_id}

        # Anchor replay at the current clean ancestor. It may be an untouched original checkpoint
        # or a RESTORED checkpoint produced by an earlier revocation; either way its parameters are
        # exactly the state a clean rerun would hold immediately before the tainted batch.
        if plan.clean_ancestor is not None:
            self.store.insert_restored_checkpoint(
                column_group, plan.clean_ancestor.recipe_version, rev_id,
                plan.clean_ancestor.params, plan.clean_ancestor.effective_weight,
                plan.clean_ancestor.tray_count, plan.clean_ancestor.digest_sha256,
                plan.clean_ancestor.parent_checkpoint_id,
            )
            restored_params = plan.clean_ancestor.params
        else:
            baseline = default_model_parameters(tainted.recipe_version)
            self.store.insert_restored_checkpoint(
                column_group, tainted.recipe_version, rev_id,
                baseline, 0.0, 0, "baseline-rollback", None,
            )
            restored_params = baseline

        replays: list[dict[str, Any]] = []
        restored_checkpoint_id = self.store.latest_checkpoint(column_group).checkpoint_id

        for batch in plan.affected_batches:
            payload = copy.deepcopy(batch.request_payload)
            payload["expected_revision"] = None
            payload["source_idempotency_key"] = batch.idempotency_key
            before_params = restored_params
            replay_key = f"{batch.idempotency_key}#replay-{rev_id}"
            result = self._process_and_commit(
                column_group, payload,
                idempotency_key_override=replay_key, persist_submission=False,
                extra_excluded_shards=revoked_ids,
            )
            restored_checkpoint_id = result["checkpoint"]["checkpoint_id"]
            restored_params = self._params_from_result(result)
            replays.append({
                "idempotency_key": batch.idempotency_key,
                "replay_idempotency_key": replay_key,
                "recipe_version": batch.recipe_version,
                "sequence_no": batch.sequence_no,
                "checkpoint_id": result["checkpoint"]["checkpoint_id"],
                "revision_no": result["checkpoint"]["revision_no"],
                "excluded_shard_ids": sorted(revoked_ids),
                "tray_count": result["checkpoint"]["tray_count"],
                "effective_weight": result["checkpoint"]["effective_weight"],
                "version_reset_applied": result["version_reset_applied"],
                "reconcile": result["reconcile"],
                "continued_from_bias": before_params.bias,
            })

        restored_rev_no = self.store.next_revision_no(column_group) - 1
        record = self.store.insert_revocation_record(
            rev_id, column_group, shard_id, reason, tainted.checkpoint_id,
            restored_checkpoint_id or "baseline-rollback", restored_rev_no,
        )
        return self._build_revocation_response(record, idempotent_replay=False, replays=tuple(replays))

    @staticmethod
    def _params_from_result(result: Mapping[str, Any]):
        from deodor_trans_opt.isomer_accum import ModelParameters

        payload = result["checkpoint"]["params"]
        return ModelParameters.from_dict(payload)

    def _build_revocation_response(
        self,
        record: RevocationRecord,
        idempotent_replay: bool,
        replays: tuple[dict[str, Any], ...],
    ) -> dict[str, Any]:
        response = record.to_dict()
        response["idempotent_replay"] = idempotent_replay
        response["replayed_batches"] = list(replays)
        latest = self.store.latest_checkpoint(record.column_group)
        response["latest_checkpoint_id"] = None if latest is None else latest.checkpoint_id
        response["latest_revision_no"] = None if latest is None else latest.revision_no
        return response

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end refinery deodorizer demo including five-mode alignment audit."""
        trays = generate_synthetic_trays(count=40, seed=1404, include_padding=True)
        submission = self.submit_batch("line-demo", trays, "demo-batch-1404", self.default_recipe.recipe_version, 0, micro_batch_size=8)
        five_mode = verify_five_mode_equivalence(
            trays, self.default_recipe, self.arbiter_policy,
            default_model_parameters(self.default_recipe.recipe_version), self.optimizer_config, micro_batch_size=8,
        )
        return {"feature_order": list(FEATURE_ORDER), "submission": submission, "five_mode_equivalence": five_mode.to_dict()}
