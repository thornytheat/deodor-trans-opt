"""Data contracts for versioned deodorizer operating-parameter normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_ORDER: tuple[str, ...] = (
    "oil_temp_c", "vacuum_mbar", "sparge_steam_pct",
    "residence_min", "linolenic_pct", "thermal_load_idx",
)
DEFAULT_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, -99999.0})


@dataclass(frozen=True)
class FeatureBounds:
    """Clamping and extreme-magnitude protection bounds for scaled features."""

    min_scale_floor: float = 1e-6
    z_score_clip: float = 12.0
    extreme_mag_threshold: float = 1e60
    tiny_mag_threshold: float = 1e-60

    def __post_init__(self) -> None:
        if self.min_scale_floor <= 0.0 or self.z_score_clip <= 0.0:
            raise ValueError("min_scale_floor and z_score_clip must be strictly positive")


@dataclass(frozen=True)
class NormRecipeVersion:
    """Pinned recipe version defining normalization centers, scales, and sentinels."""

    recipe_version: str
    centers: dict[str, float]
    scales: dict[str, float]
    sentinels: frozenset[float] = DEFAULT_SENTINELS
    bounds: FeatureBounds = field(default_factory=FeatureBounds)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.recipe_version.strip():
            raise ValueError("recipe_version cannot be empty")
        for feat in FEATURE_ORDER:
            if feat not in self.centers or feat not in self.scales:
                raise ValueError(f"missing center/scale parameter for feature: {feat}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "centers": dict(self.centers),
            "scales": dict(self.scales), "sentinels": sorted(self.sentinels),
            "min_scale_floor": self.bounds.min_scale_floor, "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ScaledTrayVector:
    """Normalized feature vector linked to its canonical tray key and recipe version."""

    canonical_key: tuple[str, int, int, int]
    column_id: str
    shard_id: str
    oil_grade: str
    recipe_version: str
    active_mask: bool
    features: tuple[float, ...]
    raw_linolenic_pct: float | None
    raw_oil_temp_c: float | None
    raw_vacuum_mbar: float | None
    raw_sparge_steam_pct: float | None
    raw_residence_min: float | None
    observed_suppression: float
    offset_bias: float
    missing_flags: tuple[bool, ...]
    clamped_features: tuple[str, ...]
    extreme_rescaled: bool
    safe_l2_norm: float

    def has_missing_channels(self) -> bool:
        return any(self.missing_flags)


@dataclass(frozen=True)
class NormalizationAudit:
    """Batch normalization telemetry counting sentinels, clamps, and extreme-scale events."""

    recipe_version: str
    total_trays: int
    active_trays: int
    sentinel_hits: int
    zero_var_clamps: int
    extreme_rescale_events: int
    vectors: tuple[ScaledTrayVector, ...]

    def to_summary(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "total_trays": self.total_trays,
            "active_trays": self.active_trays, "sentinel_hits": self.sentinel_hits,
            "zero_var_clamps": self.zero_var_clamps, "extreme_rescale_events": self.extreme_rescale_events,
        }
