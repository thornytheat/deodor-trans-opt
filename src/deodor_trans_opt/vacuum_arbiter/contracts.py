"""Data contracts for physical envelope arbitration and vacuum-leak shard isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OilGradeEnvelope:
    """Safe operating envelope for an edible oil grade inside a packed deodorizer."""

    oil_grade: str
    oil_temp_range: tuple[float, float]
    vacuum_mbar_range: tuple[float, float]
    steam_pct_range: tuple[float, float]
    residence_min_range: tuple[float, float]
    linolenic_threshold: float = 7.0
    long_tail_sensitive: bool = False
    min_long_tail_weight: float = 0.45

    def __post_init__(self) -> None:
        if self.oil_temp_range[0] >= self.oil_temp_range[1] or self.vacuum_mbar_range[0] >= self.vacuum_mbar_range[1]:
            raise ValueError("operating range lower bound must be less than upper bound")
        if not (0.0 <= self.min_long_tail_weight <= 1.0):
            raise ValueError("min_long_tail_weight must lie in [0, 1]")


@dataclass(frozen=True)
class ArbiterPolicy:
    """Refinery-wide vacuum arbitration and long-tail preservation thresholds."""

    envelopes: dict[str, OilGradeEnvelope]
    default_grade: str = "rapeseed_std"
    vacuum_leak_mbar_limit: float = 8.5
    severe_temp_ceiling_c: float = 285.0
    severe_temp_floor_c: float = 150.0
    shard_quarantine_leak_ratio: float = 0.50
    shard_downweight_leak_ratio: float = 0.25
    stuck_gauge_min_samples: int = 4
    stuck_gauge_variance_floor: float = 1e-7
    high_linolenic_cutoff_pct: float = 7.0
    sensitive_low_temp_range: tuple[float, float] = (170.0, 218.0)
    sensitive_vacuum_range: tuple[float, float] = (0.4, 3.0)

    def envelope_for(self, oil_grade: str) -> OilGradeEnvelope:
        key = oil_grade.strip().lower()
        return self.envelopes.get(key, self.envelopes[self.default_grade])


@dataclass(frozen=True)
class TrayWeightDecision:
    """Arbitration weight and diagnostic reason for a single normalized tray vector."""

    canonical_key: tuple[str, int, int, int]
    shard_id: str
    oil_grade: str
    active_mask: bool
    weight: float
    quarantined: bool
    vacuum_leak_detected: bool
    long_tail_preserved: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ShardHealthVerdict:
    """Aggregated vacuum and sensor health status for a telemetry shard."""

    shard_id: str
    active_samples: int
    leak_samples: int
    stuck_gauge: bool
    shard_multiplier: float
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "active_samples": self.active_samples,
            "leak_samples": self.leak_samples, "stuck_gauge": self.stuck_gauge,
            "shard_multiplier": round(self.shard_multiplier, 6),
            "quarantined": self.quarantined, "reason": self.reason,
        }


@dataclass(frozen=True)
class ArbitrationResult:
    """Complete batch arbitration output containing per-tray weights and shard verdicts."""

    decisions: tuple[TrayWeightDecision, ...]
    shard_verdicts: dict[str, ShardHealthVerdict]
    active_trays: int
    quarantined_trays: int
    downweighted_trays: int
    long_tail_preserved_trays: int
    effective_weight_sum: float

    def weight_map(self) -> dict[tuple[str, int, int, int], float]:
        return {item.canonical_key: item.weight for item in self.decisions}

    def to_summary(self) -> dict[str, Any]:
        return {
            "active_trays": self.active_trays, "quarantined_trays": self.quarantined_trays,
            "downweighted_trays": self.downweighted_trays,
            "long_tail_preserved_trays": self.long_tail_preserved_trays,
            "effective_weight_sum": round(self.effective_weight_sum, 8),
            "shards": {sid: v.to_dict() for sid, v in sorted(self.shard_verdicts.items())},
        }
