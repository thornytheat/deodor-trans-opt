"""Version-locked piecewise elastic-net micro-batch gradient accumulation and step updates."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from deodor_trans_opt.column_merge.contracts import DualSumPair
from deodor_trans_opt.column_merge.service import dual_add_scalar, dual_merge
from deodor_trans_opt.sparge_norm.contracts import FEATURE_ORDER, ScaledTrayVector

from .contracts import AccumulationReceipt, AccumulatorSnapshot, ModelParameters, OptimizerConfig, WeightUpdateReceipt


def default_model_parameters(recipe_version: str = "recipe-2026.04-std") -> ModelParameters:
    """Return physically grounded initial weights for TFA suppression rate prediction."""
    return ModelParameters(recipe_version, 0.78, (-0.09, -0.04, 0.05, -0.06, -0.07, -0.08), 0)


def _predict_linear(params: ModelParameters, features: tuple[float, ...]) -> float:
    return math.fsum([params.bias, *(w * x for w, x in zip(params.weights, features))])


def predict_suppression_rate(params: ModelParameters, features: tuple[float, ...]) -> float:
    """Predict bounded trans-fatty acid suppression rate in [0.0, 1.0]."""
    return max(0.0, min(1.0, _predict_linear(params, features)))


def _piecewise_loss_and_deriv(residual: float, hinge_margin: float) -> tuple[float, float]:
    abs_r = abs(residual)
    if abs_r <= hinge_margin:
        return (0.5 * residual * residual, residual)
    excess = abs_r - hinge_margin
    sign = 1.0 if residual > 0.0 else -1.0
    return (0.5 * hinge_margin * hinge_margin + hinge_margin * excess + 0.25 * excess * excess, sign * (hinge_margin + 0.5 * excess))


def _safe_l2_norm(values: Iterable[float]) -> float:
    mags = [abs(v) for v in values if math.isfinite(v)]
    peak = max(mags) if mags else 0.0
    return 0.0 if peak == 0.0 else peak * math.sqrt(math.fsum((v / peak) ** 2 for v in mags))


def _soft_threshold(value: float, threshold: float) -> float:
    return value - threshold if value > threshold else (value + threshold if value < -threshold else 0.0)


class IsomerGradientAccumulator:
    """Version-locked micro-batch gradient accumulator for deodorizer TFA suppression."""

    def __init__(self, params: ModelParameters | None = None, config: OptimizerConfig | None = None) -> None:
        self._config = config or OptimizerConfig()
        self._params = params or default_model_parameters()
        self._locked_version = self._params.recipe_version
        self._dim = len(FEATURE_ORDER)
        self._version_resets = 0
        self._clear_buffers()

    def _clear_buffers(self) -> None:
        self._active_count = 0
        self._micro_batches = 0
        self._weight_sum = DualSumPair(0.0, 0.0)
        self._loss_sum = DualSumPair(0.0, 0.0)
        self._grad_bias = DualSumPair(0.0, 0.0)
        self._grad_weights = [DualSumPair(0.0, 0.0) for _ in range(self._dim)]

    @property
    def params(self) -> ModelParameters:
        return self._params

    @property
    def config(self) -> OptimizerConfig:
        return self._config

    @property
    def locked_recipe_version(self) -> str:
        return self._locked_version

    def reset_for_version(self, new_recipe_version: str, new_params: ModelParameters | None = None) -> None:
        """Forcefully purge buffered micro-batch gradients and switch locked recipe version."""
        version_clean = new_recipe_version.strip()
        if not version_clean:
            raise ValueError("new_recipe_version cannot be empty")
        self._clear_buffers()
        self._locked_version = version_clean
        self._params = (
            new_params if new_params is not None and new_params.recipe_version == version_clean
            else default_model_parameters(version_clean)
        )
        self._version_resets += 1

    def snapshot(self) -> AccumulatorSnapshot:
        """Return an immutable snapshot of current buffered gradients."""
        return AccumulatorSnapshot(
            self._locked_version, self._active_count, self._micro_batches,
            self._weight_sum, self._loss_sum, self._grad_bias,
            tuple(self._grad_weights), self._version_resets,
        )

    def accumulate_micro_batch(
        self,
        vectors: Iterable[ScaledTrayVector],
        weight_map: Mapping[tuple[str, int, int, int], float] | None = None,
    ) -> AccumulationReceipt:
        """Accumulate gradients from one micro-batch; flushes stale state on recipe switch."""
        ordered = sorted(vectors, key=lambda item: item.canonical_key)
        active_versions = {v.recipe_version for v in ordered if v.active_mask}
        if len(active_versions) > 1:
            raise ValueError(f"mixed recipe versions in one micro-batch: {sorted(active_versions)}")

        reset_triggered, reset_reason = False, None
        if active_versions:
            incoming = next(iter(active_versions))
            if incoming != self._locked_version:
                self.reset_for_version(incoming)
                reset_triggered, reset_reason = True, "recipe_version_changed"

        lot_w = DualSumPair(0.0, 0.0)
        lot_loss = DualSumPair(0.0, 0.0)
        lot_gb = DualSumPair(0.0, 0.0)
        lot_gw = [DualSumPair(0.0, 0.0) for _ in range(self._dim)]
        accepted = 0

        for vec in ordered:
            if not vec.active_mask:
                continue
            sample_w = 1.0 if weight_map is None else float(weight_map.get(vec.canonical_key, 1.0))
            if sample_w <= 0.0 or not math.isfinite(sample_w):
                continue
            loss_i, deriv_i = _piecewise_loss_and_deriv(
                _predict_linear(self._params, vec.features) - vec.observed_suppression,
                self._config.hinge_margin,
            )
            lot_w = dual_add_scalar(lot_w, sample_w)
            lot_loss = dual_add_scalar(lot_loss, sample_w * loss_i)
            lot_gb = dual_add_scalar(lot_gb, sample_w * deriv_i)
            for idx in range(self._dim):
                lot_gw[idx] = dual_add_scalar(lot_gw[idx], sample_w * deriv_i * vec.features[idx])
            accepted += 1

        if accepted > 0:
            self._weight_sum = dual_merge(self._weight_sum, lot_w)
            self._loss_sum = dual_merge(self._loss_sum, lot_loss)
            self._grad_bias = dual_merge(self._grad_bias, lot_gb)
            for idx in range(self._dim):
                self._grad_weights[idx] = dual_merge(self._grad_weights[idx], lot_gw[idx])
            self._active_count += accepted
            self._micro_batches += 1

        return AccumulationReceipt(
            self._locked_version, reset_triggered, reset_reason, accepted,
            lot_w.value(), self._weight_sum.value(), self._micro_batches,
        )

    def absorb_snapshot(self, other: AccumulatorSnapshot) -> None:
        """Associatively merge another shard's gradient snapshot into this accumulator."""
        if other.active_count == 0 or other.weight_sum.value() <= 0.0:
            return
        if other.locked_recipe_version != self._locked_version:
            raise ValueError(f"cannot absorb gradient snapshot from {other.locked_recipe_version} into {self._locked_version}")
        self._weight_sum = dual_merge(self._weight_sum, other.weight_sum)
        self._loss_sum = dual_merge(self._loss_sum, other.loss_sum)
        self._grad_bias = dual_merge(self._grad_bias, other.grad_bias)
        for idx in range(self._dim):
            self._grad_weights[idx] = dual_merge(self._grad_weights[idx], other.grad_weights[idx])
        self._active_count += other.active_count
        self._micro_batches += other.micro_batches

    def apply_step(self) -> WeightUpdateReceipt:
        """Apply step-decay elastic-net update normalized by effective active weight, then clear."""
        w_tot = self._weight_sum.value()
        step_idx = self._params.step_count
        lr = self._config.base_lr / (1.0 + self._config.step_decay * step_idx)
        if w_tot <= 0.0 or self._active_count == 0:
            return WeightUpdateReceipt(
                self._locked_version, step_idx, lr, 0.0, 0, 0.0, 0.0,
                tuple(0.0 for _ in range(self._dim)), False, self._params,
            )

        mean_loss = self._loss_sum.value() / w_tot
        mean_gb = self._grad_bias.value() / w_tot
        mean_gw = [(self._grad_weights[i].value() / w_tot) + self._config.l2_penalty * self._params.weights[i] for i in range(self._dim)]
        grad_norm = _safe_l2_norm([mean_gb, *mean_gw])
        clipped = grad_norm > self._config.grad_clip_norm and grad_norm > 0.0
        if clipped:
            scale = self._config.grad_clip_norm / grad_norm
            mean_gb *= scale
            mean_gw = [v * scale for v in mean_gw]

        l1_thresh = lr * self._config.l1_penalty
        updated = ModelParameters(
            self._locked_version, self._params.bias - lr * mean_gb,
            tuple(_soft_threshold(self._params.weights[i] - lr * mean_gw[i], l1_thresh) for i in range(self._dim)),
            step_idx + 1,
        )
        active_snapshot = self._active_count
        self._params = updated
        self._clear_buffers()
        return WeightUpdateReceipt(
            self._locked_version, updated.step_count, lr, w_tot, active_snapshot,
            mean_loss, mean_gb, tuple(mean_gw), clipped, updated,
        )


def merge_accumulators(
    base_params: ModelParameters,
    snapshots: Iterable[AccumulatorSnapshot],
    config: OptimizerConfig | None = None,
) -> IsomerGradientAccumulator:
    """Create a merged accumulator from independent shard gradient snapshots."""
    merged = IsomerGradientAccumulator(params=base_params, config=config)
    for snap in snapshots:
        merged.absorb_snapshot(snap)
    return merged
