"""End-to-end orchestration pipeline combining capture, scaling, arbitration, merge, accum, and store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from deodor_trans_opt.column_merge import accumulate_shard_stats, merge_shard_stats, summarize_merged_moment
from deodor_trans_opt.isomer_accum import IsomerGradientAccumulator, OptimizerConfig, default_model_parameters
from deodor_trans_opt.lipid_reconcile import generate_synthetic_trays, reconcile_suppression_batch, verify_five_mode_equivalence
from deodor_trans_opt.refinery_store import RefineryStore, ShardCommitEntry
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

        recipe = self.resolve_recipe(recipe_version)
        latest = self.store.latest_checkpoint(column_group)
        if latest is not None and latest.recipe_version == recipe.recipe_version:
            pre_params, version_reset = latest.params, False
        else:
            pre_params, version_reset = default_model_parameters(recipe.recipe_version), latest is not None

        ledger = capture_window_trays(raw_trays, TrayWindowSpec(window_start_ms, window_end_ms, max(1, int(micro_batch_size))))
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
        )
        return {
            "column_group": column_group, "recipe_version": recipe.recipe_version,
            "version_reset_applied": version_reset or (reset_events > 0),
            "idempotent_replay": commit.idempotent_replay, "checkpoint": commit.checkpoint.to_dict(),
            "capture": ledger.to_summary(), "normalization": full_norm.to_summary(),
            "arbitration": arb_result.to_summary(), "moment": moment.to_dict(),
            "update": update_receipt.to_dict(), "reconcile": reconcile.to_dict(),
        }

    def list_checkpoints(self, column_group: str | None = None, recipe_version: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.store.list_checkpoints(column_group, recipe_version, limit)]

    def revoke_shard(self, column_group: str, shard_id: str, reason: str) -> dict[str, Any]:
        return self.store.revoke_shard(column_group, shard_id, reason, default_model_parameters(self.default_recipe.recipe_version)).to_dict()

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end refinery deodorizer demo including five-mode alignment audit."""
        trays = generate_synthetic_trays(count=40, seed=1404, include_padding=True)
        submission = self.submit_batch("line-demo", trays, "demo-batch-1404", self.default_recipe.recipe_version, 0, micro_batch_size=8)
        five_mode = verify_five_mode_equivalence(
            trays, self.default_recipe, self.arbiter_policy,
            default_model_parameters(self.default_recipe.recipe_version), self.optimizer_config, micro_batch_size=8,
        )
        return {"feature_order": list(FEATURE_ORDER), "submission": submission, "five_mode_equivalence": five_mode.to_dict()}
