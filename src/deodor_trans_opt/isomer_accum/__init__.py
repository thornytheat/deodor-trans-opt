"""Public API for version-locked trans-fatty acid suppression micro-batch gradient accumulation."""

from .contracts import AccumulationReceipt, AccumulatorSnapshot, ModelParameters, OptimizerConfig, WeightUpdateReceipt
from .service import IsomerGradientAccumulator, default_model_parameters, merge_accumulators, predict_suppression_rate

__all__ = [
    "AccumulationReceipt", "AccumulatorSnapshot", "IsomerGradientAccumulator",
    "ModelParameters", "OptimizerConfig", "WeightUpdateReceipt",
    "default_model_parameters", "merge_accumulators", "predict_suppression_rate",
]
