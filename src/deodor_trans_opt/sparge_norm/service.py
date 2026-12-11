"""Versioned feature scaling with sentinel isolation, extreme-scale defense, and zero-var clamp."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from deodor_trans_opt.tray_capture.contracts import TrayTelemetry

from .contracts import DEFAULT_SENTINELS, FEATURE_ORDER, FeatureBounds, NormalizationAudit, NormRecipeVersion, ScaledTrayVector


def build_default_recipe(recipe_version: str = "recipe-2026.04-std") -> NormRecipeVersion:
    """Return baseline deodorizer scaling parameters for standard edible oil refining."""
    return NormRecipeVersion(
        recipe_version=recipe_version,
        centers={
            "oil_temp_c": 228.0, "vacuum_mbar": 2.4, "sparge_steam_pct": 1.45,
            "residence_min": 52.0, "linolenic_pct": 5.5, "thermal_load_idx": 1.0,
        },
        scales={
            "oil_temp_c": 18.0, "vacuum_mbar": 0.85, "sparge_steam_pct": 0.45,
            "residence_min": 14.0, "linolenic_pct": 4.0, "thermal_load_idx": 0.35,
        },
        sentinels=DEFAULT_SENTINELS,
        bounds=FeatureBounds(),
    )


def scale_recipe_from_spec(spec: Mapping[str, Any]) -> NormRecipeVersion:
    """Construct a NormRecipeVersion from JSON configuration mapping."""
    version = str(spec.get("recipe_version") or spec.get("default_recipe_version") or "recipe-2026.04-std")
    centers_raw = spec.get("centers") or spec.get("default_centers") or {}
    scales_raw = spec.get("scales") or spec.get("default_scales") or {}
    baseline = build_default_recipe(version)
    centers = {feat: float(centers_raw.get(feat, baseline.centers[feat])) for feat in FEATURE_ORDER}
    scales = {feat: float(scales_raw.get(feat, baseline.scales[feat])) for feat in FEATURE_ORDER}
    sentinels_raw = spec.get("sentinels")
    sentinels = frozenset(float(item) for item in sentinels_raw) if sentinels_raw else DEFAULT_SENTINELS
    return NormRecipeVersion(
        recipe_version=version, centers=centers, scales=scales, sentinels=sentinels,
        bounds=FeatureBounds(min_scale_floor=float(spec.get("min_scale_floor", 1e-6))),
        metadata=dict(spec.get("metadata") or {}),
    )


def _is_missing_sentinel(value: float | None, sentinels: frozenset[float]) -> bool:
    if value is None or not math.isfinite(value):
        return True
    return any(abs(value - marker) <= 1e-9 for marker in sentinels)


def safe_vector_norm(values: Iterable[float]) -> float:
    """Compute overflow/underflow-safe Euclidean norm via peak-magnitude rescaling."""
    clean = [abs(float(v)) for v in values if math.isfinite(float(v))]
    if not clean:
        return 0.0
    peak = max(clean)
    if peak == 0.0:
        return 0.0
    return peak * math.sqrt(math.fsum((val / peak) ** 2 for val in clean))


def compute_safe_thermal_load(
    oil_temp_c: float | None,
    residence_min: float | None,
    sparge_steam_pct: float | None,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
) -> tuple[float | None, bool]:
    """Compute dimensionless thermal isomerization severity index without overflow/underflow."""
    if _is_missing_sentinel(oil_temp_c, sentinels) or _is_missing_sentinel(residence_min, sentinels) or _is_missing_sentinel(sparge_steam_pct, sentinels):
        return (None, False)
    assert oil_temp_c is not None and residence_min is not None and sparge_steam_pct is not None

    extreme_flag = (
        abs(oil_temp_c) >= 1e60 or abs(residence_min) >= 1e60 or abs(sparge_steam_pct) >= 1e60
        or (0.0 < abs(oil_temp_c) <= 1e-60) or (0.0 < abs(residence_min) <= 1e-60)
    )
    if extreme_flag:
        log_ratio = (
            math.log10(max(abs(oil_temp_c), 1e-300))
            + 0.5 * math.log10(max(abs(residence_min), 1e-300))
            - 0.25 * math.log10(max(abs(sparge_steam_pct), 1e-300))
        )
        return (1.0 + max(-20.0, min(20.0, log_ratio / 10.0)) * 0.15, True)

    temp_excess = max(-1.5, min(3.0, (oil_temp_c - 180.0) / 50.0))
    res_factor = max(0.05, min(4.0, residence_min / 60.0))
    steam_relief = 1.0 + 0.18 * max(0.0, min(5.0, sparge_steam_pct))
    return ((math.exp(0.65 * temp_excess) * res_factor) / steam_relief, False)


def _scale_single_channel(feat_name: str, raw_value: float | None, recipe: NormRecipeVersion) -> tuple[float, bool, bool, bool]:
    if _is_missing_sentinel(raw_value, recipe.sentinels):
        return (0.0, True, False, False)
    assert raw_value is not None

    center = float(recipe.centers[feat_name])
    raw_scale = abs(float(recipe.scales[feat_name]))
    was_clamped = (not math.isfinite(raw_scale)) or raw_scale < recipe.bounds.min_scale_floor
    denom = recipe.bounds.min_scale_floor if was_clamped else raw_scale

    abs_val = abs(raw_value)
    clip = recipe.bounds.z_score_clip
    was_extreme = abs_val >= recipe.bounds.extreme_mag_threshold or (0.0 < abs_val <= recipe.bounds.tiny_mag_threshold)
    if was_extreme:
        if abs_val >= recipe.bounds.extreme_mag_threshold:
            scaled_val = clip if raw_value >= 0.0 else -clip
        else:
            scaled_val = max(-clip, min(clip, (raw_value / denom) - (center / denom)))
        return (scaled_val, False, was_clamped, True)

    z_val = (raw_value - center) / denom
    if not math.isfinite(z_val):
        return (0.0, True, was_clamped, True)
    return (max(-clip, min(clip, z_val)), False, was_clamped, False)


def normalize_tray_record(tray: TrayTelemetry, recipe: NormRecipeVersion) -> ScaledTrayVector:
    """Normalize a single TrayTelemetry observation under a pinned recipe version."""
    if not tray.active_mask:
        return ScaledTrayVector(
            canonical_key=tray.canonical_key(), column_id=tray.column_id, shard_id=tray.shard_id,
            oil_grade=tray.oil_grade, recipe_version=recipe.recipe_version, active_mask=False,
            features=tuple(0.0 for _ in FEATURE_ORDER), raw_linolenic_pct=None, raw_oil_temp_c=None,
            raw_vacuum_mbar=None, raw_sparge_steam_pct=None, raw_residence_min=None,
            observed_suppression=0.0, offset_bias=0.0,
            missing_flags=tuple(False for _ in FEATURE_ORDER), clamped_features=(),
            extreme_rescaled=False, safe_l2_norm=0.0,
        )

    thermal_idx, any_extreme = compute_safe_thermal_load(
        tray.oil_temp_c, tray.residence_min, tray.sparge_steam_pct, sentinels=recipe.sentinels,
    )
    raw_map: dict[str, float | None] = {
        "oil_temp_c": tray.oil_temp_c, "vacuum_mbar": tray.vacuum_mbar,
        "sparge_steam_pct": tray.sparge_steam_pct, "residence_min": tray.residence_min,
        "linolenic_pct": tray.linolenic_pct, "thermal_load_idx": thermal_idx,
    }
    scaled_list: list[float] = []
    missing_list: list[bool] = []
    clamped_list: list[str] = []
    for feat_name in FEATURE_ORDER:
        s_val, is_miss, is_clamp, is_ext = _scale_single_channel(feat_name, raw_map[feat_name], recipe)
        scaled_list.append(s_val)
        missing_list.append(is_miss)
        if is_clamp:
            clamped_list.append(feat_name)
        if is_ext:
            any_extreme = True

    obs_clean = 0.0 if _is_missing_sentinel(tray.observed_suppression, recipe.sentinels) else max(0.0, min(1.0, tray.observed_suppression))
    clean_raw = lambda v: None if _is_missing_sentinel(v, recipe.sentinels) else v
    return ScaledTrayVector(
        canonical_key=tray.canonical_key(), column_id=tray.column_id, shard_id=tray.shard_id,
        oil_grade=tray.oil_grade, recipe_version=recipe.recipe_version, active_mask=True,
        features=tuple(scaled_list), raw_linolenic_pct=clean_raw(tray.linolenic_pct),
        raw_oil_temp_c=clean_raw(tray.oil_temp_c), raw_vacuum_mbar=clean_raw(tray.vacuum_mbar),
        raw_sparge_steam_pct=clean_raw(tray.sparge_steam_pct), raw_residence_min=clean_raw(tray.residence_min),
        observed_suppression=obs_clean, offset_bias=tray.offset_bias if math.isfinite(tray.offset_bias) else 0.0,
        missing_flags=tuple(missing_list), clamped_features=tuple(clamped_list),
        extreme_rescaled=any_extreme, safe_l2_norm=safe_vector_norm(scaled_list),
    )


def normalize_tray_batch(trays: Iterable[TrayTelemetry], recipe: NormRecipeVersion) -> NormalizationAudit:
    """Normalize a collection of trays and return vectors plus audit counters."""
    vectors = [normalize_tray_record(tray, recipe) for tray in trays]
    active_vecs = [v for v in vectors if v.active_mask]
    return NormalizationAudit(
        recipe_version=recipe.recipe_version, total_trays=len(vectors), active_trays=len(active_vecs),
        sentinel_hits=sum(sum(1 for f in v.missing_flags if f) for v in active_vecs),
        zero_var_clamps=sum(len(v.clamped_features) for v in active_vecs),
        extreme_rescale_events=sum(1 for v in active_vecs if v.extreme_rescaled),
        vectors=tuple(vectors),
    )
