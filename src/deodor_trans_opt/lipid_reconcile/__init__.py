"""Public API for pre/post reconciliation, five-mode equivalence replay, and benchmarks."""

from .contracts import BenchmarkMetrics, FaultReplaySummary, FaultScenarioResult, FiveModeReplayResult, ReconcileReport
from .service import generate_synthetic_trays, reconcile_suppression_batch, run_benchmark, run_fault_replay, verify_five_mode_equivalence

__all__ = [
    "BenchmarkMetrics", "FaultReplaySummary", "FaultScenarioResult", "FiveModeReplayResult",
    "ReconcileReport", "generate_synthetic_trays", "reconcile_suppression_batch",
    "run_benchmark", "run_fault_replay", "verify_five_mode_equivalence",
]
