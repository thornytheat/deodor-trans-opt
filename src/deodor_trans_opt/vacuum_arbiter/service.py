"""Vacuum-leak shard arbitration, physical envelope checks, and sensitive-oil preservation."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from deodor_trans_opt.sparge_norm.contracts import ScaledTrayVector

from .contracts import ArbiterPolicy, ArbitrationResult, OilGradeEnvelope, ShardHealthVerdict, TrayWeightDecision

_DEFAULT_GRADE_ROWS: tuple[tuple[str, tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], bool, float], ...] = (
    ("rapeseed_std", (205.0, 255.0), (1.0, 5.5), (0.6, 2.8), (30.0, 85.0), False, 0.2),
    ("soybean_std", (210.0, 260.0), (1.0, 5.5), (0.7, 3.0), (30.0, 90.0), False, 0.2),
    ("flaxseed_high_c183", (175.0, 215.0), (0.5, 2.8), (0.5, 3.8), (35.0, 120.0), True, 0.45),
    ("perilla_high_c183", (172.0, 212.0), (0.5, 2.6), (0.5, 3.8), (40.0, 125.0), True, 0.45),
    ("sunflower_winterized", (200.0, 252.0), (0.9, 5.0), (0.6, 2.6), (28.0, 80.0), False, 0.2),
)


def build_default_arbiter_policy() -> ArbiterPolicy:
    """Build standard edible oil refining envelopes covering standard and high-C18:3 grades."""
    envelopes = {
        name: OilGradeEnvelope(name, t_rng, v_rng, s_rng, r_rng, 7.0, sensitive, min_w)
        for name, t_rng, v_rng, s_rng, r_rng, sensitive, min_w in _DEFAULT_GRADE_ROWS
    }
    return ArbiterPolicy(envelopes=envelopes, default_grade="rapeseed_std")


def policy_from_grade_config(config: Mapping[str, Any]) -> ArbiterPolicy:
    """Create an ArbiterPolicy from oil_grades.json mapping."""
    base = build_default_arbiter_policy()
    envelopes = dict(base.envelopes)
    for grade_name, entry in (config.get("grades") or {}).items():
        key = str(grade_name).strip().lower()
        envelopes[key] = OilGradeEnvelope(
            oil_grade=key,
            oil_temp_range=(float(entry["oil_temp_range"][0]), float(entry["oil_temp_range"][1])),
            vacuum_mbar_range=(float(entry["vacuum_mbar_range"][0]), float(entry["vacuum_mbar_range"][1])),
            steam_pct_range=(float(entry["steam_pct_range"][0]), float(entry["steam_pct_range"][1])),
            residence_min_range=(float(entry["residence_min_range"][0]), float(entry["residence_min_range"][1])),
            linolenic_threshold=float(entry.get("linolenic_threshold", 7.0)),
            long_tail_sensitive=bool(entry.get("long_tail_sensitive", False)),
            min_long_tail_weight=float(entry.get("min_long_tail_weight", 0.45)),
        )
    return ArbiterPolicy(
        envelopes=envelopes,
        default_grade="rapeseed_std" if "rapeseed_std" in envelopes else next(iter(envelopes)),
        vacuum_leak_mbar_limit=float(config.get("vacuum_leak_mbar_limit", base.vacuum_leak_mbar_limit)),
        stuck_gauge_variance_floor=float(config.get("stuck_gauge_variance_floor", base.stuck_gauge_variance_floor)),
    )


def _range_excess(value: float | None, bounds: tuple[float, float]) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    lo, hi = bounds
    span = max(hi - lo, 1e-6)
    return (lo - value) / span if value < lo else ((value - hi) / span if value > hi else 0.0)


def _is_high_linolenic_long_tail(vec: ScaledTrayVector, env: OilGradeEnvelope, policy: ArbiterPolicy) -> bool:
    high_c183 = env.long_tail_sensitive or (vec.raw_linolenic_pct is not None and vec.raw_linolenic_pct >= policy.high_linolenic_cutoff_pct)
    if not high_c183:
        return False
    temp_ok = vec.raw_oil_temp_c is not None and policy.sensitive_low_temp_range[0] <= vec.raw_oil_temp_c <= policy.sensitive_low_temp_range[1]
    vac_ok = vec.raw_vacuum_mbar is not None and policy.sensitive_vacuum_range[0] <= vec.raw_vacuum_mbar <= policy.sensitive_vacuum_range[1]
    return temp_ok and vac_ok


def arbitrate_single_tray(vec: ScaledTrayVector, policy: ArbiterPolicy | None = None) -> TrayWeightDecision:
    """Evaluate one normalized tray observation purely from its own readings and grade envelope."""
    pol = policy or build_default_arbiter_policy()
    if not vec.active_mask:
        return TrayWeightDecision(vec.canonical_key, vec.shard_id, vec.oil_grade, False, 0.0, False, False, False, ("inactive_slot_masked",))

    if vec.raw_vacuum_mbar is not None and (vec.raw_vacuum_mbar > pol.vacuum_leak_mbar_limit or vec.raw_vacuum_mbar < 0.0):
        return TrayWeightDecision(vec.canonical_key, vec.shard_id, vec.oil_grade, True, 0.0, True, True, False, ("vacuum_leak_exceeded",))

    if vec.raw_oil_temp_c is not None and (vec.raw_oil_temp_c > pol.severe_temp_ceiling_c or vec.raw_oil_temp_c < pol.severe_temp_floor_c):
        return TrayWeightDecision(vec.canonical_key, vec.shard_id, vec.oil_grade, True, 0.0, True, False, False, ("temperature_physical_breach",))

    env = pol.envelope_for(vec.oil_grade)
    reasons: list[str] = []
    long_tail_valid = _is_high_linolenic_long_tail(vec, env, pol)
    temp_excess = 0.0 if long_tail_valid else _range_excess(vec.raw_oil_temp_c, env.oil_temp_range)
    vac_excess = 0.0 if long_tail_valid else _range_excess(vec.raw_vacuum_mbar, env.vacuum_mbar_range)
    steam_excess = _range_excess(vec.raw_sparge_steam_pct, env.steam_pct_range)
    res_excess = _range_excess(vec.raw_residence_min, env.residence_min_range)
    if long_tail_valid:
        reasons.append("high_c183_long_tail_protected")

    penalty = 1.4 * vac_excess + 1.1 * temp_excess + 0.5 * steam_excess + 0.4 * res_excess
    missing_cnt = sum(1 for flag in vec.missing_flags if flag)
    if missing_cnt > 0:
        penalty += 0.2 * missing_cnt
        reasons.append("partial_channel_missing")
    if vec.extreme_rescaled:
        penalty += 1.5
        reasons.append("extreme_scale_downweighted")

    weight = math.exp(-penalty) if penalty > 0.0 else 1.0
    if long_tail_valid:
        weight = max(max(env.min_long_tail_weight, 0.45), weight)
    elif weight < 0.05:
        reasons.append("severe_envelope_drift")
        return TrayWeightDecision(vec.canonical_key, vec.shard_id, vec.oil_grade, True, 0.0, True, False, False, tuple(reasons))

    if not reasons:
        reasons.append("nominal")
    return TrayWeightDecision(vec.canonical_key, vec.shard_id, vec.oil_grade, True, min(1.0, max(0.0, weight)), False, False, long_tail_valid, tuple(reasons))


def assess_shard_health(vectors: Iterable[ScaledTrayVector], policy: ArbiterPolicy | None = None) -> dict[str, ShardHealthVerdict]:
    """Detect systemic vacuum-leak or stuck-gauge anomalies grouped by shard_id."""
    pol = policy or build_default_arbiter_policy()
    grouped: dict[str, list[ScaledTrayVector]] = {}
    for vec in vectors:
        if vec.active_mask:
            grouped.setdefault(vec.shard_id, []).append(vec)

    verdicts: dict[str, ShardHealthVerdict] = {}
    for shard_id in sorted(grouped):
        items = grouped[shard_id]
        n_active = len(items)
        vac_readings = [v.raw_vacuum_mbar for v in items if v.raw_vacuum_mbar is not None]
        leak_cnt = sum(1 for val in vac_readings if val > pol.vacuum_leak_mbar_limit or val < 0.0)
        high_c183_cnt = sum(1 for v in items if _is_high_linolenic_long_tail(v, pol.envelope_for(v.oil_grade), pol))
        leak_ratio = leak_cnt / n_active if n_active > 0 else 0.0

        stuck_gauge = False
        if len(vac_readings) >= pol.stuck_gauge_min_samples:
            anchor = vac_readings[0]
            shifted = [v - anchor for v in vac_readings]
            mean_s = math.fsum(shifted) / len(shifted)
            var_s = math.fsum((d - mean_s) ** 2 for d in shifted) / len(shifted)
            if var_s <= pol.stuck_gauge_variance_floor and anchor >= 5.2:
                stuck_gauge = True

        if leak_ratio >= pol.shard_quarantine_leak_ratio:
            verdicts[shard_id] = ShardHealthVerdict(shard_id, n_active, leak_cnt, stuck_gauge, 0.0, True, "shard_vacuum_leak_quarantine")
        elif leak_ratio >= pol.shard_downweight_leak_ratio or stuck_gauge:
            mult = 0.25 if stuck_gauge else max(0.2, 1.0 - leak_ratio)
            if high_c183_cnt == n_active and leak_cnt == 0:
                mult = max(mult, 0.65)
            reason = "shard_stuck_gauge_downweight" if stuck_gauge else "shard_partial_leak_downweight"
            verdicts[shard_id] = ShardHealthVerdict(shard_id, n_active, leak_cnt, stuck_gauge, mult, False, reason)
        else:
            verdicts[shard_id] = ShardHealthVerdict(shard_id, n_active, leak_cnt, False, 1.0, False, "healthy")
    return verdicts


def arbitrate_batch(
    vectors: Iterable[ScaledTrayVector],
    policy: ArbiterPolicy | None = None,
    apply_shard_penalty: bool = True,
) -> ArbitrationResult:
    """Arbitrate an entire batch of normalized tray vectors with optional shard-level verdicts."""
    pol = policy or build_default_arbiter_policy()
    vec_list = list(vectors)
    shard_verdicts = assess_shard_health(vec_list, pol) if apply_shard_penalty else {}

    decisions: list[TrayWeightDecision] = []
    active_trays = quarantined_trays = downweighted_trays = long_tail_preserved = 0
    weights_acc: list[float] = []

    for vec in vec_list:
        base = arbitrate_single_tray(vec, pol)
        if not base.active_mask:
            decisions.append(base)
            continue
        active_trays += 1
        verdict = shard_verdicts.get(vec.shard_id)
        final_w, final_q, reasons = base.weight, base.quarantined, list(base.reasons)

        if verdict is not None and not final_q:
            if verdict.quarantined:
                final_w, final_q = 0.0, True
                reasons.append(verdict.reason)
            elif verdict.shard_multiplier < 1.0:
                final_w *= verdict.shard_multiplier
                if base.long_tail_preserved and verdict.leak_samples == 0:
                    final_w = max(final_w, pol.envelope_for(vec.oil_grade).min_long_tail_weight)
                reasons.append(verdict.reason)

        if final_q or final_w == 0.0:
            quarantined_trays += 1
        elif final_w < 0.999999:
            downweighted_trays += 1
        if base.long_tail_preserved and not final_q and final_w > 0.0:
            long_tail_preserved += 1

        weights_acc.append(final_w)
        decisions.append(
            TrayWeightDecision(
                base.canonical_key, base.shard_id, base.oil_grade, True, final_w,
                final_q, base.vacuum_leak_detected, base.long_tail_preserved and not final_q, tuple(reasons),
            )
        )

    return ArbitrationResult(
        tuple(decisions), shard_verdicts, active_trays, quarantined_trays,
        downweighted_trays, long_tail_preserved, math.fsum(weights_acc),
    )
