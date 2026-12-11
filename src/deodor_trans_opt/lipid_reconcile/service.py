"""Reconciliation, five-mode equivalence verification, fault replay, and O(N) benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Iterable, Mapping

from deodor_trans_opt.column_merge import accumulate_shard_stats, merge_shard_stats, reduce_offset_signal_moment, summarize_merged_moment
from deodor_trans_opt.isomer_accum import IsomerGradientAccumulator, ModelParameters, OptimizerConfig, default_model_parameters, merge_accumulators, predict_suppression_rate
from deodor_trans_opt.refinery_store import RefineryStore, ShardCommitEntry, StoreConflictError
from deodor_trans_opt.sparge_norm import NormRecipeVersion, ScaledTrayVector, build_default_recipe, normalize_tray_batch
from deodor_trans_opt.tray_capture import TrayTelemetry, TrayWindowSpec, capture_window_trays, partition_by_column_shards, slice_micro_lots
from deodor_trans_opt.vacuum_arbiter import ArbiterPolicy, arbitrate_batch, build_default_arbiter_policy

from .contracts import BenchmarkMetrics, FaultReplaySummary, FaultScenarioResult, FiveModeReplayResult, ReconcileReport


def reconcile_suppression_batch(
    vectors: Iterable[ScaledTrayVector], weight_map: Mapping[tuple[str, int, int, int], float],
    pre_params: ModelParameters, post_params: ModelParameters, expected_effective_weight: float | None = None,
) -> ReconcileReport:
    """Compare pre-batch and post-batch TFA suppression prediction errors and weight conservation."""
    pre_abs, post_abs, pre_sq, post_sq, weights = [], [], [], [], []
    max_post, active = 0.0, 0
    for vec in vectors:
        w = float(weight_map.get(vec.canonical_key, 0.0)) if vec.active_mask else 0.0
        if w <= 0.0:
            continue
        active += 1
        weights.append(w)
        e_pre = abs(predict_suppression_rate(pre_params, vec.features) - vec.observed_suppression)
        e_post = abs(predict_suppression_rate(post_params, vec.features) - vec.observed_suppression)
        pre_abs.append(w * e_pre)
        post_abs.append(w * e_post)
        pre_sq.append(w * e_pre * e_pre)
        post_sq.append(w * e_post * e_post)
        max_post = max(max_post, e_post)

    w_sum = math.fsum(weights)
    if w_sum <= 0.0:
        return ReconcileReport(post_params.recipe_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, expected_effective_weight is None or abs(expected_effective_weight) <= 1e-11)
    pre_mae, post_mae = math.fsum(pre_abs) / w_sum, math.fsum(post_abs) / w_sum
    return ReconcileReport(
        post_params.recipe_version, active, w_sum, pre_mae, post_mae,
        math.sqrt(math.fsum(pre_sq) / w_sum), math.sqrt(math.fsum(post_sq) / w_sum),
        max_post, pre_mae - post_mae, expected_effective_weight is None or abs(w_sum - expected_effective_weight) <= 1e-10,
    )


def generate_synthetic_trays(count: int = 48, seed: int = 1404, start_epoch_ms: int = 1712700000000, include_padding: bool = True) -> list[TrayTelemetry]:
    """Generate deterministic refinery deodorizer tray telemetry across columns and grades."""
    rng = random.Random(seed)
    columns, grades = ("COL-A1", "COL-A2", "COL-B1", "COL-B2"), ("rapeseed_std", "soybean_std", "flaxseed_high_c183", "sunflower_winterized")
    trays: list[TrayTelemetry] = []
    for idx in range(count):
        col, grade, lvl, ts = columns[idx % 4], grades[(idx // 4) % 4], (idx % 8) + 1, start_epoch_ms + idx * 1000
        if include_padding and idx % 13 == 12:
            trays.append(TrayTelemetry(col, lvl, ts, idx, grade, "EMPTY_BED", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"shard-{col}", False, 0.0))
            continue
        if grade == "flaxseed_high_c183":
            oil_temp, vacuum, steam, res, c183 = 192.0 + rng.uniform(-8.0, 12.0), 1.3 + rng.uniform(-0.3, 0.7), 1.9 + rng.uniform(-0.3, 0.6), 68.0 + rng.uniform(-10.0, 18.0), 48.0 + rng.uniform(-4.0, 5.0)
        else:
            oil_temp, vacuum, steam, res, c183 = 228.0 + rng.uniform(-14.0, 18.0), 2.3 + rng.uniform(-0.6, 1.1), 1.45 + rng.uniform(-0.35, 0.55), 52.0 + rng.uniform(-12.0, 16.0), 5.0 + rng.uniform(-2.0, 3.5)
        obs = max(0.35, min(0.98, 0.88 - ((oil_temp - 210.0) * 0.0042 + (res - 45.0) * 0.0018) + (steam * 0.032 - vacuum * 0.015) - 0.0016 * c183))
        trays.append(TrayTelemetry(col, lvl, ts, idx, grade, "ACTIVE", oil_temp, vacuum, steam, res, c183, obs, f"shard-{col}", True, 1e9 + idx * 0.25))
    return trays


def _execute_batched_mode(
    trays: Iterable[TrayTelemetry], recipe: NormRecipeVersion, policy: ArbiterPolicy,
    base_params: ModelParameters, config: OptimizerConfig, lot_size: int,
) -> tuple[ModelParameters, float, tuple[float, ...], str]:
    acc, shard_stats = IsomerGradientAccumulator(params=base_params, config=config), []
    for lot in slice_micro_lots(trays, micro_batch_size=lot_size):
        norm = normalize_tray_batch(lot.trays, recipe)
        wmap = arbitrate_batch(norm.vectors, policy, apply_shard_penalty=False).weight_map()
        acc.accumulate_micro_batch(norm.vectors, wmap)
        shard_stats.append(accumulate_shard_stats(norm.vectors, wmap))
    merged, receipt = summarize_merged_moment(merge_shard_stats(shard_stats)), acc.apply_step()
    return (receipt.updated_params, receipt.effective_weight, merged.feature_means, merged.canonical_digest)


def verify_five_mode_equivalence(
    trays: Iterable[TrayTelemetry], recipe: NormRecipeVersion | None = None, policy: ArbiterPolicy | None = None,
    base_params: ModelParameters | None = None, config: OptimizerConfig | None = None, micro_batch_size: int = 6, tolerance: float = 1e-10,
) -> FiveModeReplayResult:
    """Verify numerical identity across single, micro-batch, full, shuffled, and sharded modes."""
    rec, pol, cfg = recipe or build_default_recipe(), policy or build_default_arbiter_policy(), config or OptimizerConfig()
    params, tray_list = base_params or default_model_parameters(rec.recipe_version), list(trays)
    shuffled_trays = list(tray_list)
    random.Random(202611).shuffle(shuffled_trays)

    shard_snaps, shard_stats = [], []
    for shard_trays in partition_by_column_shards(tray_list).values():
        norm = normalize_tray_batch(shard_trays, rec)
        wmap = arbitrate_batch(norm.vectors, pol, apply_shard_penalty=False).weight_map()
        sub = IsomerGradientAccumulator(params=params, config=cfg)
        sub.accumulate_micro_batch(norm.vectors, wmap)
        shard_snaps.append(sub.snapshot())
        shard_stats.append(accumulate_shard_stats(norm.vectors, wmap))
    s_rcpt, s_mom = merge_accumulators(params, shard_snaps, config=cfg).apply_step(), summarize_merged_moment(merge_shard_stats(shard_stats))

    modes = {
        "single_tray": _execute_batched_mode(tray_list, rec, pol, params, cfg, 1),
        "micro_batch": _execute_batched_mode(tray_list, rec, pol, params, cfg, micro_batch_size),
        "full_batch": _execute_batched_mode(tray_list, rec, pol, params, cfg, max(1, len(tray_list))),
        "shuffled": _execute_batched_mode(shuffled_trays, rec, pol, params, cfg, micro_batch_size),
        "shard_split": (s_rcpt.updated_params, s_rcpt.effective_weight, s_mom.feature_means, s_mom.canonical_digest),
    }
    ref_p, ref_w, ref_m, _ = modes["full_batch"]
    max_w = max_b = max_m = max_ew = 0.0
    for m_p, m_w, m_m, _ in modes.values():
        max_b, max_ew = max(max_b, abs(m_p.bias - ref_p.bias)), max(max_ew, abs(m_w - ref_w))
        max_w = max(max_w, *(abs(a - b) for a, b in zip(m_p.weights, ref_p.weights)))
        max_m = max(max_m, *(abs(a - b) for a, b in zip(m_m, ref_m)))
    return FiveModeReplayResult(
        tuple(modes.keys()), sum(1 for t in tray_list if t.active_mask), tolerance,
        max_w, max_b, max_m, max_ew, max(max_w, max_b, max_m, max_ew) <= tolerance, {k: v[3] for k, v in modes.items()},
    )


def run_benchmark(tray_count: int = 600, batch_cap: int = 12) -> BenchmarkMetrics:
    """Measure O(N) throughput, P95 micro-batch latency, and peak tracemalloc memory."""
    trays = generate_synthetic_trays(count=max(1, tray_count), seed=1404, include_padding=True)
    recipe, policy = build_default_recipe(), build_default_arbiter_policy()
    acc = IsomerGradientAccumulator(params=default_model_parameters(recipe.recipe_version))
    tracemalloc.start()
    t0 = time.perf_counter()
    ledger = capture_window_trays(trays, TrayWindowSpec(micro_batch_size=max(1, batch_cap)))
    lot_durations: list[float] = []
    for lot in ledger.lots:
        lt0 = time.perf_counter()
        norm = normalize_tray_batch(lot.trays, recipe)
        acc.accumulate_micro_batch(norm.vectors, arbitrate_batch(norm.vectors, policy, apply_shard_penalty=False).weight_map())
        lot_durations.append((time.perf_counter() - lt0) * 1000.0)
    acc.apply_step()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lot_durations.sort()
    p95_ms = lot_durations[min(len(lot_durations) - 1, int(math.ceil(0.95 * len(lot_durations))) - 1)] if lot_durations else 0.0
    return BenchmarkMetrics(len(trays), ledger.active_trays, max(1, batch_cap), len(ledger.lots), elapsed_ms, (len(trays) / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0, p95_ms, peak_bytes / 1024.0)


def run_fault_replay() -> FaultReplaySummary:
    """Execute end-to-end fault injection scenarios verifying every numeric and storage invariant."""
    scenarios: list[FaultScenarioResult] = []
    recipe, policy = build_default_recipe(), build_default_arbiter_policy()
    base_trays = generate_synthetic_trays(count=32, seed=77, include_padding=True)
    active_only = [t for t in base_trays if t.active_mask]

    w_led = capture_window_trays([
        TrayTelemetry("COL-A1", 1, 999, 1, "rapeseed_std", "ACTIVE", 225.0, 2.1, 1.4, 50.0, 5.0, 0.85),
        TrayTelemetry("COL-A1", 2, 1000, 2, "rapeseed_std", "ACTIVE", 226.0, 2.2, 1.5, 51.0, 5.1, 0.84),
        TrayTelemetry("COL-A1", 3, 2000, 3, "rapeseed_std", "ACTIVE", 227.0, 2.3, 1.5, 52.0, 5.2, 0.83),
    ], TrayWindowSpec(1000, 2000))
    scenarios.append(FaultScenarioResult("window_half_open_clipping", w_led.active_trays == 1 and w_led.clipped_before_start == 1 and w_led.clipped_at_or_after_end == 1, f"kept={w_led.active_trays}"))

    m_with = summarize_merged_moment(accumulate_shard_stats(normalize_tray_batch(base_trays, recipe).vectors))
    m_pure = summarize_merged_moment(accumulate_shard_stats(normalize_tray_batch(active_only, recipe).vectors))
    pad_diff = max(abs(a - b) for a, b in zip(m_with.feature_means, m_pure.feature_means))
    scenarios.append(FaultScenarioResult("padding_mask_isolation", pad_diff <= 1e-12, f"max_diff={pad_diff:.2e}"))

    s_norm = normalize_tray_batch([TrayTelemetry("COL-A1", 4, 1500, 4, "rapeseed_std", "ACTIVE", -999.0, float("nan"), 1.4, 50.0, None, 0.8)], recipe)
    scenarios.append(FaultScenarioResult("sentinel_isolation", s_norm.sentinel_hits >= 3 and all(math.isfinite(v) for v in s_norm.vectors[0].features), f"hits={s_norm.sentinel_hits}"))

    zv_recipe = NormRecipeVersion("recipe-zero-var", dict(recipe.centers), {k: (0.0 if k == "vacuum_mbar" else v) for k, v in recipe.scales.items()})
    e_norm = normalize_tray_batch([TrayTelemetry("COL-A1", 5, 1600, 5, "rapeseed_std", "ACTIVE", 1e120, 2.4, 1e-120, 52.0, 5.5, 0.8)], zv_recipe)
    scenarios.append(FaultScenarioResult("extreme_scale_and_zero_var", e_norm.zero_var_clamps >= 1 and e_norm.extreme_rescale_events >= 1 and all(math.isfinite(v) for v in e_norm.vectors[0].features), f"clamps={e_norm.zero_var_clamps}"))

    _, s_mean, s_var = reduce_offset_signal_moment([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0])
    five_res = verify_five_mode_equivalence(base_trays, recipe, policy)
    scenarios.append(FaultScenarioResult("offset_cancellation_and_five_mode", five_res.equivalent and abs(s_var - 1.25) <= 1e-12 and abs(s_mean - 1.5) <= 1e-12, f"delta={five_res.max_weight_delta:.2e},var={s_var:.4f}"))

    arb_res = arbitrate_batch(normalize_tray_batch([
        TrayTelemetry("COL-X1", 1, 3000, 1, "rapeseed_std", "ACTIVE", 230.0, 12.5, 1.5, 50.0, 5.0, 0.6, "shard-leak"),
        TrayTelemetry("COL-X1", 2, 3001, 2, "rapeseed_std", "ACTIVE", 232.0, 11.8, 1.5, 50.0, 5.0, 0.62, "shard-leak"),
        TrayTelemetry("COL-F1", 1, 3002, 3, "flaxseed_high_c183", "ACTIVE", 184.0, 1.1, 2.2, 85.0, 52.0, 0.91, "shard-flax"),
    ], recipe).vectors, policy, apply_shard_penalty=True)
    flax_w = arb_res.weight_map()[("COL-F1", 1, 3002, 3)]
    scenarios.append(FaultScenarioResult("vacuum_leak_and_high_c183_preserve", arb_res.shard_verdicts["shard-leak"].quarantined and flax_w >= 0.45, f"flax_w={flax_w:.2f}"))

    acc = IsomerGradientAccumulator(params=default_model_parameters(recipe.recipe_version))
    acc.accumulate_micro_batch(normalize_tray_batch(active_only[:4], recipe).vectors)
    rcpt_v2 = acc.accumulate_micro_batch(normalize_tray_batch(active_only[4:8], build_default_recipe("recipe-2026.05-flax")).vectors)
    scenarios.append(FaultScenarioResult("recipe_version_switch_reset", rcpt_v2.reset_triggered and acc.snapshot().active_count == 4, f"reset={rcpt_v2.reset_triggered}"))

    store = RefineryStore(":memory:")
    try:
        p0 = default_model_parameters(recipe.recipe_version)
        first = store.commit_checkpoint("line-fault", recipe.recipe_version, "idem-f1", 0, p0, 10.0, 10, "dig-1", [ShardCommitEntry("sh-clean", 10, 10.0)])
        replay = store.commit_checkpoint("line-fault", recipe.recipe_version, "idem-f1", 0, p0, 10.0, 10, "dig-1", [ShardCommitEntry("sh-clean", 10, 10.0)])
        conflict = False
        try:
            store.commit_checkpoint("line-fault", recipe.recipe_version, "idem-f2", 0, p0, 8.0, 8, "dig-2")
        except StoreConflictError:
            conflict = True
        scenarios.append(FaultScenarioResult("idempotency_and_optimistic_lock", (not first.idempotent_replay) and replay.idempotent_replay and conflict, f"conflict={conflict}"))
        p1 = ModelParameters(recipe.recipe_version, 0.72, tuple(v - 0.01 for v in p0.weights), step_count=2)
        store.commit_checkpoint("line-fault", recipe.recipe_version, "idem-f3", 1, p1, 6.0, 6, "dig-3", [ShardCommitEntry("sh-tainted", 6, 6.0)])
        rev = store.revoke_shard("line-fault", "sh-tainted", "late_vacuum_leak", p0)
        restored = store.latest_checkpoint("line-fault")
        scenarios.append(FaultScenarioResult("late_shard_revocation_rollback", restored is not None and abs(restored.params.bias - p0.bias) <= 1e-12, f"restored={rev.restored_revision_no}"))

        retry_rev = store.revoke_shard("line-fault", "sh-tainted", "late_vacuum_leak", p0)
        scenarios.append(FaultScenarioResult(
            "shard_revocation_idempotent_retry",
            retry_rev.revocation_id == rev.revocation_id and store.health_snapshot().revocation_count == 1,
            f"ledger_rows={store.health_snapshot().revocation_count}",
        ))
    finally:
        store.close()

    replay_ok, replay_detail = _run_recovery_replay_scenario()
    scenarios.append(FaultScenarioResult("revocation_replay_matches_clean_rerun", replay_ok, replay_detail))

    passed_cnt = sum(1 for item in scenarios if item.passed)
    return FaultReplaySummary(len(scenarios), passed_cnt, passed_cnt == len(scenarios), tuple(scenarios))


def _run_recovery_replay_scenario() -> tuple[bool, str]:
    """End-to-end check that revoking a faulty shard reproduces a clean rerun without that shard."""
    from deodor_trans_opt.pipeline import DeodorPipeline

    def build_trays(seed: int, shard_id: str) -> list:
        trays = [item.to_dict() for item in generate_synthetic_trays(count=16, seed=seed)]
        for item in trays:
            item["shard_id"] = shard_id
        return trays

    clean = DeodorPipeline(":memory:")
    try:
        clean.submit_batch("line-replay", build_trays(31, "sh-good"), "rk1", expected_revision=0)
        clean.submit_batch("line-replay", build_trays(33, "sh-after"), "rk3", expected_revision=1)
        expected = clean.store.latest_checkpoint("line-replay")
    finally:
        clean.close()

    tainted = DeodorPipeline(":memory:")
    try:
        tainted.submit_batch("line-replay", build_trays(31, "sh-good"), "rk1", expected_revision=0)
        tainted.submit_batch("line-replay", build_trays(32, "sh-leak"), "rk2", expected_revision=1)
        tainted.submit_batch("line-replay", build_trays(33, "sh-after"), "rk3", expected_revision=2)
        response = tainted.revoke_shard("line-replay", "sh-leak", "vacuum_seal_leak")
        recovered = tainted.store.latest_checkpoint("line-replay")
        if recovered is None or expected is None:
            return (False, "missing checkpoint")
        bias_match = abs(recovered.params.bias - expected.params.bias) <= 1e-12
        weights_match = recovered.params.weights == expected.params.weights
        steps_match = recovered.params.step_count == expected.params.step_count
        replayed = [item["idempotency_key"] for item in response["replayed_batches"]]
        scope_ok = replayed == ["rk2", "rk3"]
        clean_survives = any(
            item.idempotency_key == "rk1" and item.status == "ACTIVE"
            for item in tainted.store.list_checkpoints("line-replay", limit=50)
        )
        passed = bias_match and weights_match and steps_match and scope_ok and clean_survives
        return (passed, f"bias_match={bias_match},weights_match={weights_match},scope={replayed},clean_survives={clean_survives}")
    finally:
        tainted.close()
