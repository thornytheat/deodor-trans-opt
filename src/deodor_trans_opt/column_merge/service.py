"""Deterministic multi-column reduction with exact dual-component sums and anchor-shifted moments."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping

from deodor_trans_opt.sparge_norm.contracts import FEATURE_ORDER, ScaledTrayVector
from deodor_trans_opt.vacuum_arbiter.contracts import ArbitrationResult

from .contracts import DualSumPair, MergedColumnMoment, ShardSufficientStats


def _error_free_two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    bb = s - a
    return (s, (a - (s - bb)) + (b - bb))


def dual_add_scalar(pair: DualSumPair, value: float) -> DualSumPair:
    """Add a scalar float into a two-component sum without losing low-order bits."""
    s1, e1 = _error_free_two_sum(pair.hi, value)
    hi_out, lo_out = _error_free_two_sum(s1, pair.lo + e1)
    return DualSumPair(hi=hi_out, lo=lo_out)


def dual_merge(left: DualSumPair, right: DualSumPair) -> DualSumPair:
    """Merge two dual-component sums associatively to extended precision."""
    s1, e1 = _error_free_two_sum(left.hi, right.hi)
    s2, e2 = _error_free_two_sum(left.lo, right.lo)
    s3, e3 = _error_free_two_sum(s1, e1 + s2)
    hi_out, lo_out = _error_free_two_sum(s3, e2 + e3)
    return DualSumPair(hi=hi_out, lo=lo_out)


def _exact_dual_from_terms(terms: Iterable[float]) -> DualSumPair:
    seq = list(terms)
    if not seq:
        return DualSumPair(0.0, 0.0)
    hi = math.fsum(seq)
    acc = DualSumPair(0.0, 0.0)
    for val in seq:
        acc = dual_add_scalar(acc, val)
    hi_final, lo_final = _error_free_two_sum(hi, acc.lo + (acc.hi - hi))
    return DualSumPair(hi=hi_final, lo=lo_final)


def _merge_centered_m2(w_a: float, mean_a: float, m2_a: float, w_b: float, mean_b: float, m2_b: float) -> float:
    if w_a <= 0.0:
        return max(0.0, m2_b)
    if w_b <= 0.0:
        return max(0.0, m2_a)
    delta = mean_b - mean_a
    cross = (delta * delta) * ((w_a * w_b) / (w_a + w_b))
    return max(0.0, math.fsum((m2_a, m2_b, cross)))


def _canonical_digest_for_keys(keys: Iterable[tuple[str, int, int, int]]) -> str:
    hasher = hashlib.sha256()
    for col, lvl, ts, seq in sorted(keys):
        hasher.update(f"{col}|{lvl}|{ts}|{seq}\n".encode("utf-8"))
    return hasher.hexdigest()[:16]


def _empty_shard(shard_ids: tuple[str, ...], recipe_version: str, masked_count: int) -> ShardSufficientStats:
    dim = len(FEATURE_ORDER)
    return ShardSufficientStats(
        shard_ids=shard_ids, recipe_version=recipe_version, active_count=0, masked_count=masked_count,
        weight_sum=DualSumPair(0.0, 0.0), feature_weighted_sums=tuple(DualSumPair(0.0, 0.0) for _ in range(dim)),
        feature_m2=tuple(0.0 for _ in range(dim)), target_weighted_sum=DualSumPair(0.0, 0.0),
        target_m2=0.0, signal_anchor=None, signal_shifted_mean=0.0, signal_m2=0.0,
        canonical_digest=_canonical_digest_for_keys(()),
    )


def reduce_offset_signal_moment(
    values: Iterable[float],
    weights: Iterable[float] | None = None,
) -> tuple[float, float, float]:
    """Compute (anchor, shifted_mean, weighted_variance) immune to large-offset cancellation."""
    val_list = [float(v) for v in values]
    if not val_list:
        return (0.0, 0.0, 0.0)
    w_list = [1.0] * len(val_list) if weights is None else [float(w) for w in weights]
    if len(w_list) != len(val_list):
        raise ValueError("values and weights must have equal length")

    pairs = [(v, w) for v, w in zip(val_list, w_list) if w > 0.0 and math.isfinite(v)]
    if not pairs:
        return (0.0, 0.0, 0.0)
    anchor = pairs[0][0]
    w_sum = math.fsum(w for _, w in pairs)
    shifted = [(v - anchor, w) for v, w in pairs]
    shifted_mean = math.fsum(w * d for d, w in shifted) / w_sum
    m2 = math.fsum(w * ((d - shifted_mean) ** 2) for d, w in shifted)
    return (anchor, shifted_mean, max(0.0, m2 / w_sum))


def accumulate_shard_stats(
    vectors: Iterable[ScaledTrayVector],
    weight_map: Mapping[tuple[str, int, int, int], float] | ArbitrationResult | None = None,
) -> ShardSufficientStats:
    """Compute canonical-sorted sufficient statistics for a shard or micro-lot."""
    ordered = sorted(vectors, key=lambda item: item.canonical_key)
    if not ordered:
        return _empty_shard((), "empty", 0)

    versions = {v.recipe_version for v in ordered if v.active_mask}
    if len(versions) > 1:
        raise ValueError(f"cannot merge mixed recipe versions in one shard: {sorted(versions)}")
    recipe_version = next(iter(versions)) if versions else ordered[0].recipe_version
    w_lookup = weight_map.weight_map() if isinstance(weight_map, ArbitrationResult) else weight_map

    active_rows: list[tuple[ScaledTrayVector, float]] = []
    masked_count = 0
    shard_set: set[str] = set()
    for vec in ordered:
        shard_set.add(vec.shard_id)
        if not vec.active_mask:
            masked_count += 1
            continue
        w = 1.0 if w_lookup is None else float(w_lookup.get(vec.canonical_key, 1.0))
        if w <= 0.0 or not math.isfinite(w):
            masked_count += 1
            continue
        active_rows.append((vec, w))

    if not active_rows:
        return _empty_shard(tuple(sorted(shard_set)), recipe_version, masked_count)

    w_pair = _exact_dual_from_terms(w for _, w in active_rows)
    w_total = w_pair.value()
    dim = len(FEATURE_ORDER)
    feat_sums: list[DualSumPair] = []
    feat_m2: list[float] = []
    for idx in range(dim):
        f_pair = _exact_dual_from_terms(w * vec.features[idx] for vec, w in active_rows)
        f_mean = f_pair.value() / w_total
        feat_sums.append(f_pair)
        feat_m2.append(max(0.0, math.fsum(w * ((vec.features[idx] - f_mean) ** 2) for vec, w in active_rows)))

    tgt_pair = _exact_dual_from_terms(w * vec.observed_suppression for vec, w in active_rows)
    tgt_mean = tgt_pair.value() / w_total
    tgt_m2 = math.fsum(w * ((vec.observed_suppression - tgt_mean) ** 2) for vec, w in active_rows)

    anchor = active_rows[0][0].offset_bias
    shifted_vals = [(vec.offset_bias - anchor) + vec.observed_suppression for vec, _ in active_rows]
    sig_mean = math.fsum(w * d for (_, w), d in zip(active_rows, shifted_vals)) / w_total
    sig_m2 = math.fsum(w * ((d - sig_mean) ** 2) for (_, w), d in zip(active_rows, shifted_vals))

    return ShardSufficientStats(
        shard_ids=tuple(sorted(shard_set)), recipe_version=recipe_version, active_count=len(active_rows),
        masked_count=masked_count, weight_sum=w_pair, feature_weighted_sums=tuple(feat_sums),
        feature_m2=tuple(feat_m2), target_weighted_sum=tgt_pair, target_m2=max(0.0, tgt_m2),
        signal_anchor=anchor, signal_shifted_mean=sig_mean, signal_m2=max(0.0, sig_m2),
        canonical_digest=_canonical_digest_for_keys(vec.canonical_key for vec, _ in active_rows),
    )


def _merge_two_shards(left: ShardSufficientStats, right: ShardSufficientStats) -> ShardSufficientStats:
    combined_ids = tuple(sorted(set(left.shard_ids) | set(right.shard_ids)))
    if left.active_count == 0 or right.active_count == 0:
        src = right if left.active_count == 0 else left
        ver = src.recipe_version if src.recipe_version != "empty" else left.recipe_version
        return ShardSufficientStats(
            combined_ids, ver, src.active_count, left.masked_count + right.masked_count,
            src.weight_sum, src.feature_weighted_sums, src.feature_m2, src.target_weighted_sum,
            src.target_m2, src.signal_anchor, src.signal_shifted_mean, src.signal_m2, src.canonical_digest,
        )
    if left.recipe_version != right.recipe_version:
        raise ValueError(f"cannot merge shards across recipe versions: {left.recipe_version} vs {right.recipe_version}")

    w_a, w_b = left.weight_sum.value(), right.weight_sum.value()
    w_merged = dual_merge(left.weight_sum, right.weight_sum)
    w_tot = w_merged.value()

    merged_fsums = tuple(dual_merge(a, b) for a, b in zip(left.feature_weighted_sums, right.feature_weighted_sums))
    merged_fm2 = tuple(
        _merge_centered_m2(w_a, left.feature_weighted_sums[i].value() / w_a, left.feature_m2[i],
                           w_b, right.feature_weighted_sums[i].value() / w_b, right.feature_m2[i])
        for i in range(len(left.feature_weighted_sums))
    )
    tgt_merged = dual_merge(left.target_weighted_sum, right.target_weighted_sum)
    tgt_m2 = _merge_centered_m2(
        w_a, left.target_weighted_sum.value() / w_a, left.target_m2,
        w_b, right.target_weighted_sum.value() / w_b, right.target_m2,
    )
    anchor_a, anchor_b = left.signal_anchor or 0.0, right.signal_anchor or 0.0
    rebased_b = right.signal_shifted_mean + (anchor_b - anchor_a)
    merged_sig_mean = left.signal_shifted_mean + (rebased_b - left.signal_shifted_mean) * (w_b / w_tot)
    merged_sig_m2 = _merge_centered_m2(w_a, left.signal_shifted_mean, left.signal_m2, w_b, rebased_b, right.signal_m2)
    merged_digest = hashlib.sha256("|".join(sorted((left.canonical_digest, right.canonical_digest))).encode("utf-8")).hexdigest()[:16]

    return ShardSufficientStats(
        combined_ids, left.recipe_version, left.active_count + right.active_count,
        left.masked_count + right.masked_count, w_merged, merged_fsums, merged_fm2,
        tgt_merged, tgt_m2, anchor_a, merged_sig_mean, merged_sig_m2, merged_digest,
    )


def merge_shard_stats(shards: Iterable[ShardSufficientStats]) -> ShardSufficientStats:
    """Deterministically merge an iterable of shard sufficient statistics in canonical shard order."""
    ordered = sorted(shards, key=lambda item: (item.shard_ids, item.canonical_digest))
    if not ordered:
        return accumulate_shard_stats(())
    acc = ordered[0]
    for nxt in ordered[1:]:
        acc = _merge_two_shards(acc, nxt)
    return acc


def summarize_merged_moment(stats: ShardSufficientStats) -> MergedColumnMoment:
    """Project merged sufficient statistics into final means and variances."""
    w_tot = stats.weight_sum.value()
    dim = len(stats.feature_weighted_sums)
    if w_tot <= 0.0:
        return MergedColumnMoment(
            stats.recipe_version, stats.shard_ids, stats.active_count, stats.masked_count, 0.0,
            tuple(0.0 for _ in range(dim)), tuple(0.0 for _ in range(dim)),
            0.0, 0.0, 0.0, stats.signal_anchor, 0.0, stats.canonical_digest,
        )
    return MergedColumnMoment(
        stats.recipe_version, stats.shard_ids, stats.active_count, stats.masked_count, w_tot,
        stats.feature_means(), tuple(max(0.0, m2 / w_tot) for m2 in stats.feature_m2),
        stats.target_mean(), max(0.0, stats.target_m2 / w_tot),
        stats.signal_shifted_mean, stats.signal_anchor, max(0.0, stats.signal_m2 / w_tot),
        stats.canonical_digest,
    )
