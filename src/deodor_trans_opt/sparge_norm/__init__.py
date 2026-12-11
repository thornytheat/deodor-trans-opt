"""Public API for versioned sparge-steam and thermal feature normalization."""

from .contracts import DEFAULT_SENTINELS, FEATURE_ORDER, FeatureBounds, NormalizationAudit, NormRecipeVersion, ScaledTrayVector
from .service import build_default_recipe, compute_safe_thermal_load, normalize_tray_batch, normalize_tray_record, safe_vector_norm, scale_recipe_from_spec

__all__ = [
    "DEFAULT_SENTINELS", "FEATURE_ORDER", "FeatureBounds", "NormalizationAudit",
    "NormRecipeVersion", "ScaledTrayVector", "build_default_recipe",
    "compute_safe_thermal_load", "normalize_tray_batch", "normalize_tray_record",
    "safe_vector_norm", "scale_recipe_from_spec",
]
