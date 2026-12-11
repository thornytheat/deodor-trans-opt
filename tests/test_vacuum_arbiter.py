"""Unit tests for vacuum_arbiter leak isolation, stuck-gauge downweight, and high-C18:3 preservation."""

from __future__ import annotations

import unittest

from deodor_trans_opt.sparge_norm import build_default_recipe, normalize_tray_batch
from deodor_trans_opt.tray_capture import TrayTelemetry
from deodor_trans_opt.vacuum_arbiter import (
    arbitrate_batch,
    arbitrate_single_tray,
    assess_shard_health,
    build_default_arbiter_policy,
    policy_from_grade_config,
)


def _mk_tray(
    seq: int,
    grade: str = "rapeseed_std",
    temp: float = 228.0,
    vac: float = 2.2,
    steam: float = 1.5,
    res: float = 52.0,
    c183: float = 5.0,
    shard: str = "shard-1",
    active: bool = True,
) -> TrayTelemetry:
    return TrayTelemetry(
        column_id="COL-A1",
        tray_level=(seq % 6) + 1,
        sample_epoch_ms=1712700000000 + seq * 1000,
        seq_no=seq,
        oil_grade=grade,
        tray_state="ACTIVE" if active else "EMPTY_BED",
        oil_temp_c=temp,
        vacuum_mbar=vac,
        sparge_steam_pct=steam,
        residence_min=res,
        linolenic_pct=c183,
        observed_suppression=0.86,
        shard_id=shard,
        active_mask=active,
    )


class TestVacuumArbiter(unittest.TestCase):
    def test_vacuum_leak_tray_is_quarantined_to_zero_weight(self) -> None:
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        vec = normalize_tray_batch([_mk_tray(1, vac=12.4)], recipe).vectors[0]
        decision = arbitrate_single_tray(vec, policy)
        self.assertTrue(decision.quarantined)
        self.assertTrue(decision.vacuum_leak_detected)
        self.assertEqual(decision.weight, 0.0)

    def test_high_linolenic_flaxseed_low_temp_long_tail_is_preserved(self) -> None:
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        # Flaxseed running gentle low-temp (182 C) and long residence (95 min) with high C18:3 (52%).
        flax = _mk_tray(1, grade="flaxseed_high_c183", temp=182.0, vac=1.1, steam=2.4, res=95.0, c183=52.0)
        # Even under generic unknown grade label, raw C18:3 >= 7.0% triggers long-tail protection.
        generic_high = _mk_tray(2, grade="rapeseed_std", temp=186.0, vac=1.2, steam=2.0, res=78.0, c183=11.5)
        vecs = normalize_tray_batch([flax, generic_high], recipe).vectors
        res = arbitrate_batch(vecs, policy, apply_shard_penalty=True)
        for dec in res.decisions:
            self.assertFalse(dec.quarantined)
            self.assertTrue(dec.long_tail_preserved)
            self.assertGreaterEqual(dec.weight, 0.45)

    def test_shard_level_vacuum_leak_quarantines_entire_faulty_shard(self) -> None:
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        trays = [
            _mk_tray(1, vac=11.5, shard="shard-bad"),
            _mk_tray(2, vac=10.2, shard="shard-bad"),
            _mk_tray(3, vac=2.5, shard="shard-bad"),
            _mk_tray(4, vac=2.1, shard="shard-good"),
            _mk_tray(5, vac=2.3, shard="shard-good"),
        ]
        vecs = normalize_tray_batch(trays, recipe).vectors
        res = arbitrate_batch(vecs, policy, apply_shard_penalty=True)
        self.assertTrue(res.shard_verdicts["shard-bad"].quarantined)
        self.assertFalse(res.shard_verdicts["shard-good"].quarantined)
        self.assertEqual(res.weight_map()[vecs[2].canonical_key], 0.0)
        self.assertEqual(res.weight_map()[vecs[3].canonical_key], 1.0)

    def test_stuck_elevated_pressure_gauge_downweights_shard(self) -> None:
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        trays = [_mk_tray(i, vac=6.0, shard="shard-stuck") for i in range(5)]
        vecs = normalize_tray_batch(trays, recipe).vectors
        verdicts = assess_shard_health(vecs, policy)
        self.assertTrue(verdicts["shard-stuck"].stuck_gauge)
        self.assertLess(verdicts["shard-stuck"].shard_multiplier, 0.5)

    def test_inactive_masked_tray_always_gets_zero_weight(self) -> None:
        recipe = build_default_recipe()
        policy = build_default_arbiter_policy()
        vecs = normalize_tray_batch([_mk_tray(1, active=False)], recipe).vectors
        res = arbitrate_batch(vecs, policy)
        self.assertEqual(res.active_trays, 0)
        self.assertEqual(res.effective_weight_sum, 0.0)
        self.assertEqual(res.decisions[0].weight, 0.0)

    def test_policy_loads_custom_grade_config_and_rejects_severe_temp(self) -> None:
        cfg = {
            "grades": {
                "walnut_high_c183": {
                    "oil_temp_range": [174.0, 210.0],
                    "vacuum_mbar_range": [0.5, 2.5],
                    "steam_pct_range": [0.6, 3.2],
                    "residence_min_range": [35.0, 110.0],
                    "long_tail_sensitive": True,
                    "min_long_tail_weight": 0.55,
                }
            },
            "vacuum_leak_mbar_limit": 8.0,
        }
        policy = policy_from_grade_config(cfg)
        recipe = build_default_recipe()
        overheat = normalize_tray_batch([_mk_tray(1, grade="walnut_high_c183", temp=305.0)], recipe).vectors[0]
        dec = arbitrate_single_tray(overheat, policy)
        self.assertTrue(dec.quarantined)
        self.assertEqual(dec.weight, 0.0)


if __name__ == "__main__":
    unittest.main()
