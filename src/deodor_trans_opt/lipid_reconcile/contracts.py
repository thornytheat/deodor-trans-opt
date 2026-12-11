"""Data contracts for TFA suppression reconciliation, five-mode replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReconcileReport:
    """Pre-batch vs post-batch suppression rate error reconciliation and weight conservation."""

    recipe_version: str
    active_trays: int
    effective_weight: float
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    max_abs_error_post: float
    mae_improvement: float
    weight_conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "active_trays": self.active_trays,
            "effective_weight": round(self.effective_weight, 8), "pre_mae": round(self.pre_mae, 8),
            "post_mae": round(self.post_mae, 8), "pre_rmse": round(self.pre_rmse, 8),
            "post_rmse": round(self.post_rmse, 8), "max_abs_error_post": round(self.max_abs_error_post, 8),
            "mae_improvement": round(self.mae_improvement, 8), "weight_conserved": self.weight_conserved,
        }


@dataclass(frozen=True)
class FiveModeReplayResult:
    """Numeric alignment audit across single, micro-batch, full, shuffled, and sharded modes."""

    modes_checked: tuple[str, ...]
    active_trays: int
    tolerance: float
    max_weight_delta: float
    max_bias_delta: float
    max_moment_delta: float
    effective_weight_delta: float
    equivalent: bool
    mode_digests: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "modes_checked": list(self.modes_checked), "active_trays": self.active_trays,
            "tolerance": self.tolerance, "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta, "max_moment_delta": self.max_moment_delta,
            "effective_weight_delta": self.effective_weight_delta, "equivalent": self.equivalent,
            "mode_digests": dict(self.mode_digests),
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, tail latency, and peak memory metrics for O(N) batch execution."""

    trays_total: int
    active_trays: int
    batch_cap: int
    lot_count: int
    elapsed_ms: float
    trays_per_sec: float
    p95_ms: float
    peak_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "trays_total": self.trays_total, "active_trays": self.active_trays, "batch_cap": self.batch_cap,
            "lot_count": self.lot_count, "elapsed_ms": round(self.elapsed_ms, 3),
            "trays_per_sec": round(self.trays_per_sec, 2), "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
        }


@dataclass(frozen=True)
class FaultScenarioResult:
    """Outcome of a single fault-injection replay scenario."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class FaultReplaySummary:
    """Aggregate report of all fault-injection scenarios."""

    total_scenarios: int
    passed_scenarios: int
    all_passed: bool
    scenarios: tuple[FaultScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_scenarios": self.total_scenarios, "passed_scenarios": self.passed_scenarios,
            "all_passed": self.all_passed, "scenarios": [item.to_dict() for item in self.scenarios],
        }
