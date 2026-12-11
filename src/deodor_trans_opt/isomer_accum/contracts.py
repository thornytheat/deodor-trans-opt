"""Data contracts for version-locked piecewise elastic-net micro-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deodor_trans_opt.column_merge.contracts import DualSumPair
from deodor_trans_opt.sparge_norm.contracts import FEATURE_ORDER


@dataclass(frozen=True)
class OptimizerConfig:
    """Hyperparameters for piecewise elastic-net gradient accumulation with step decay."""

    base_lr: float = 0.08
    step_decay: float = 0.05
    l1_penalty: float = 0.002
    l2_penalty: float = 0.01
    hinge_margin: float = 0.04
    grad_clip_norm: float = 5.0

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0 or self.hinge_margin <= 0.0 or self.grad_clip_norm <= 0.0:
            raise ValueError("base_lr, hinge_margin, and grad_clip_norm must be positive")
        if self.step_decay < 0.0 or self.l1_penalty < 0.0 or self.l2_penalty < 0.0:
            raise ValueError("decay and regularization penalties must be non-negative")


@dataclass(frozen=True)
class ModelParameters:
    """Version-tagged deodorizer trans-acid suppression model parameters."""

    recipe_version: str
    bias: float
    weights: tuple[float, ...]
    step_count: int = 0

    def __post_init__(self) -> None:
        if len(self.weights) != len(FEATURE_ORDER):
            raise ValueError(f"weights length must equal {len(FEATURE_ORDER)}")

    def to_dict(self) -> dict[str, Any]:
        return {"recipe_version": self.recipe_version, "bias": self.bias, "weights": list(self.weights), "step_count": self.step_count}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModelParameters":
        return cls(str(payload["recipe_version"]), float(payload["bias"]), tuple(float(v) for v in payload["weights"]), int(payload.get("step_count", 0)))


@dataclass(frozen=True)
class AccumulatorSnapshot:
    """Immutable snapshot of buffered micro-batch gradients and version lock state."""

    locked_recipe_version: str
    active_count: int
    micro_batches: int
    weight_sum: DualSumPair
    loss_sum: DualSumPair
    grad_bias: DualSumPair
    grad_weights: tuple[DualSumPair, ...]
    version_resets: int

    def mean_grad_bias(self) -> float:
        w = self.weight_sum.value()
        return 0.0 if w <= 0.0 else self.grad_bias.value() / w

    def mean_grad_weights(self) -> tuple[float, ...]:
        w = self.weight_sum.value()
        return tuple(0.0 for _ in self.grad_weights) if w <= 0.0 else tuple(p.value() / w for p in self.grad_weights)

    def mean_loss(self) -> float:
        w = self.weight_sum.value()
        return 0.0 if w <= 0.0 else self.loss_sum.value() / w


@dataclass(frozen=True)
class AccumulationReceipt:
    """Diagnostic receipt returned after accumulating one micro-batch."""

    recipe_version: str
    reset_triggered: bool
    reset_reason: str | None
    trays_accepted: int
    effective_weight_added: float
    cumulative_weight: float
    micro_batches_buffered: int


@dataclass(frozen=True)
class WeightUpdateReceipt:
    """Receipt describing one completed elastic-net parameter update step."""

    recipe_version: str
    step_index: int
    learning_rate: float
    effective_weight: float
    active_trays: int
    mean_loss: float
    mean_grad_bias: float
    mean_grad_weights: tuple[float, ...]
    grad_clipped: bool
    updated_params: ModelParameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "step_index": self.step_index,
            "learning_rate": round(self.learning_rate, 10), "effective_weight": round(self.effective_weight, 8),
            "active_trays": self.active_trays, "mean_loss": round(self.mean_loss, 10),
            "grad_clipped": self.grad_clipped, "updated_params": self.updated_params.to_dict(),
        }
