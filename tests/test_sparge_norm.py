"""Unit tests for sparge_norm versioned scaling, sentinel isolation, and extreme-scale defense."""

from __future__ import annotations

import math
import unittest

from deodor_trans_opt.sparge_norm import (
    FEATURE_ORDER,
    NormRecipeVersion,
    build_default_recipe,
    compute_safe_thermal_load,
    normalize_tray_batch,
    normalize_tray_record,
    safe_vector_norm,
    scale_recipe_from_spec,
)
from deodor_trans_opt.tray_capture import TrayTelemetry


def _tray(
    temp: float | None = 228.0,
    vac: float | None = 2.4,
    steam: float | None = 1.45,
    res: float | None = 52.0,
    c183: float | None = 5.5,
    active: bool = True,
    obs: float = 0.85,
) -> TrayTelemetry:
    return TrayTelemetry(
        column_id="COL-A1",
        tray_level=2,
        sample_epoch_ms=1712700001000,
        seq_no=1,
        oil_grade="rapeseed_std",
        tray_state="ACTIVE" if active else "PADDING",
        oil_temp_c=temp,
        vacuum_mbar=vac,
        sparge_steam_pct=steam,
        residence_min=res,
        linolenic_pct=c183,
        observed_suppression=obs,
        shard_id="shard-a1",
        active_mask=active,
    )


class TestSpargeNorm(unittest.TestCase):
    def test_sentinels_nan_inf_none_are_isolated_from_features(self) -> None:
        recipe = build_default_recipe()
        bad = _tray(temp=-999.0, vac=float("nan"), steam=float("inf"), res=None, c183=-9999.0)
        vec = normalize_tray_record(bad, recipe)
        self.assertTrue(all(vec.missing_flags))
        self.assertEqual(vec.features, (0.0,) * len(FEATURE_ORDER))
        self.assertIsNone(vec.raw_oil_temp_c)
        self.assertIsNone(vec.raw_vacuum_mbar)
        self.assertIsNone(vec.raw_linolenic_pct)

    def test_extreme_large_and_tiny_scales_never_overflow_or_underflow(self) -> None:
        recipe = build_default_recipe()
        huge = _tray(temp=1e120, vac=2.4, steam=1e120, res=52.0, c183=5.5)
        tiny = _tray(temp=1e-120, vac=2.4, steam=1e-120, res=1e-120, c183=1e-120)
        audit = normalize_tray_batch([huge, tiny], recipe)
        self.assertEqual(audit.extreme_rescale_events, 2)
        for vec in audit.vectors:
            self.assertTrue(all(math.isfinite(x) for x in vec.features))
            self.assertTrue(math.isfinite(vec.safe_l2_norm))
        self.assertGreater(safe_vector_norm([1e150, 1e150]), 1e150)
        self.assertGreater(safe_vector_norm([1e-150, 1e-150]), 0.0)

    def test_zero_variance_channel_is_safely_clamped(self) -> None:
        base = build_default_recipe("recipe-flat-vac")
        zero_var = NormRecipeVersion(
            recipe_version="recipe-flat-vac",
            centers=dict(base.centers),
            scales={k: (0.0 if k == "vacuum_mbar" else v) for k, v in base.scales.items()},
        )
        vec = normalize_tray_record(_tray(vac=2.400001), zero_var)
        self.assertIn("vacuum_mbar", vec.clamped_features)
        self.assertTrue(all(math.isfinite(x) for x in vec.features))

    def test_inactive_masked_tray_produces_zero_vector_without_audit_noise(self) -> None:
        recipe = build_default_recipe()
        masked = _tray(temp=-999.0, vac=float("nan"), active=False)
        audit = normalize_tray_batch([masked], recipe)
        self.assertEqual(audit.active_trays, 0)
        self.assertEqual(audit.sentinel_hits, 0)
        self.assertFalse(audit.vectors[0].active_mask)
        self.assertEqual(audit.vectors[0].features, (0.0,) * len(FEATURE_ORDER))

    def test_compute_safe_thermal_load_monotonic_with_temperature(self) -> None:
        cool, ext1 = compute_safe_thermal_load(190.0, 50.0, 1.5)
        hot, ext2 = compute_safe_thermal_load(250.0, 50.0, 1.5)
        self.assertFalse(ext1)
        self.assertFalse(ext2)
        assert cool is not None and hot is not None
        self.assertGreater(hot, cool)

    def test_recipe_from_spec_and_version_tagging(self) -> None:
        spec = {
            "recipe_version": "recipe-custom-v9",
            "centers": {"oil_temp_c": 200.0},
            "scales": {"oil_temp_c": 10.0},
            "min_scale_floor": 1e-5,
            "metadata": {"nir_lot": "CAL-2026-04"},
        }
        recipe = scale_recipe_from_spec(spec)
        self.assertEqual(recipe.recipe_version, "recipe-custom-v9")
        self.assertEqual(recipe.centers["oil_temp_c"], 200.0)
        self.assertEqual(recipe.scales["oil_temp_c"], 10.0)
        vec = normalize_tray_record(_tray(temp=210.0), recipe)
        self.assertAlmostEqual(vec.features[0], 1.0, places=9)
        self.assertEqual(vec.recipe_version, "recipe-custom-v9")

    def test_observed_suppression_sentinel_is_clamped_safely(self) -> None:
        recipe = build_default_recipe()
        vec = normalize_tray_record(_tray(obs=-999.0), recipe)
        self.assertEqual(vec.observed_suppression, 0.0)
        high = normalize_tray_record(_tray(obs=1.45), recipe)
        self.assertEqual(high.observed_suppression, 1.0)


if __name__ == "__main__":
    unittest.main()
