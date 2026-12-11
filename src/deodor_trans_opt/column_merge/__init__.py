"""Public API for deterministic multi-column shard reduction and numeric alignment."""

from .contracts import DualSumPair, MergedColumnMoment, ShardSufficientStats
from .service import accumulate_shard_stats, dual_add_scalar, dual_merge, merge_shard_stats, reduce_offset_signal_moment, summarize_merged_moment

__all__ = [
    "DualSumPair", "MergedColumnMoment", "ShardSufficientStats", "accumulate_shard_stats",
    "dual_add_scalar", "dual_merge", "merge_shard_stats", "reduce_offset_signal_moment", "summarize_merged_moment",
]
