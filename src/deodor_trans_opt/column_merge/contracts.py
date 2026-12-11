"""Data contracts for deterministic multi-column shard sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DualSumPair:
    """Two-component floating sum storing primary magnitude and exact rounding residual."""

    hi: float = 0.0
    lo: float = 0.0

    def value(self) -> float:
        return self.hi + self.lo


@dataclass(frozen=True)
class ShardSufficientStats:
    """Associative sufficient statistics for one deodorizer column shard or micro-lot."""

    shard_ids: tuple[str, ...]
    recipe_version: str
    active_count: int
    masked_count: int
    weight_sum: DualSumPair
    feature_weighted_sums: tuple[DualSumPair, ...]
    feature_m2: tuple[float, ...]
    target_weighted_sum: DualSumPair
    target_m2: float
    signal_anchor: float | None
    signal_shifted_mean: float
    signal_m2: float
    canonical_digest: str

    def feature_means(self) -> tuple[float, ...]:
        w_total = self.weight_sum.value()
        if w_total <= 0.0:
            return tuple(0.0 for _ in self.feature_weighted_sums)
        return tuple(pair.value() / w_total for pair in self.feature_weighted_sums)

    def target_mean(self) -> float:
        w_total = self.weight_sum.value()
        if w_total <= 0.0:
            return 0.0
        return self.target_weighted_sum.value() / w_total


@dataclass(frozen=True)
class MergedColumnMoment:
    """Final merged summary across deodorizer columns with offset-invariant moments."""

    recipe_version: str
    shard_ids: tuple[str, ...]
    active_count: int
    masked_count: int
    effective_weight: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    target_mean: float
    target_variance: float
    signal_mean_offset_delta: float
    signal_anchor: float | None
    signal_variance: float
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "shard_ids": list(self.shard_ids),
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "effective_weight": self.effective_weight,
            "feature_means": [round(v, 12) for v in self.feature_means],
            "feature_variances": [round(v, 12) for v in self.feature_variances],
            "target_mean": round(self.target_mean, 12),
            "target_variance": round(self.target_variance, 12),
            "signal_mean_offset_delta": round(self.signal_mean_offset_delta, 12),
            "signal_anchor": self.signal_anchor,
            "signal_variance": round(self.signal_variance, 12),
            "canonical_digest": self.canonical_digest,
        }
