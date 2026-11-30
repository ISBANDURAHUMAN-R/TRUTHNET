"""
TRUTHNET Phase 7 — Training-Only Feature Normalizer
Computes mean and standard deviation strictly from training-split valid entries.
Never fits on validation/test data and never treats masked-missing entries as zero.
"""

from typing import Dict, Any, Optional
import numpy as np


class FeatureNormalizerError(ValueError):
    """Raised on invalid shapes, unfitted transform calls, or all-NaN inputs."""


class TrainingOnlyFeatureNormalizer:
    """
    Mask-aware z-score feature normalizer fitted strictly on training data.
    Missing entries (valid_mask == False) remain zeroed in output AND are kept
    explicitly masked so downstream models never mistake missing values for 0.0.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = float(eps)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.feature_dim: Optional[int] = None
        self.fitted: bool = False
        self.fit_sample_counts: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> "TrainingOnlyFeatureNormalizer":
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise FeatureNormalizerError(f"Expected non-empty 2D array (N, D), got {arr.shape}.")

        if valid_mask is None:
            mask = np.isfinite(arr)
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != arr.shape:
                raise FeatureNormalizerError(
                    f"valid_mask shape {mask.shape} does not match features shape {arr.shape}."
                )
            mask = mask & np.isfinite(arr)

        n_samples, dim = arr.shape
        means = np.zeros(dim, dtype=np.float64)
        stds = np.ones(dim, dtype=np.float64)
        counts = np.zeros(dim, dtype=np.int64)

        for d in range(dim):
            valid_vals = arr[mask[:, d], d]
            counts[d] = int(valid_vals.size)
            if valid_vals.size > 0:
                m = float(np.mean(valid_vals))
                s = float(np.std(valid_vals))
                means[d] = m
                stds[d] = s if s > self.eps else 1.0

        self.mean = means.astype(np.float32)
        self.std = stds.astype(np.float32)
        self.feature_dim = dim
        self.fit_sample_counts = counts
        self.fitted = True
        return self

    def transform(self, features: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        if not self.fitted or self.mean is None or self.std is None:
            raise FeatureNormalizerError("Normalizer must be fitted on training data before transform().")

        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.feature_dim:
            raise FeatureNormalizerError(
                f"Expected shape (N, {self.feature_dim}), got {arr.shape}."
            )

        if valid_mask is None:
            mask = np.isfinite(arr)
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != arr.shape:
                raise FeatureNormalizerError(
                    f"valid_mask shape {mask.shape} does not match features shape {arr.shape}."
                )
            mask = mask & np.isfinite(arr)

        safe_arr = np.where(mask, arr, 0.0)
        normed = (safe_arr - self.mean) / self.std
        normed = np.where(mask, normed, 0.0).astype(np.float32)
        return normed, mask

    def fit_transform(self, features: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        self.fit(features, valid_mask=valid_mask)
        return self.transform(features, valid_mask=valid_mask)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "eps": self.eps,
            "fitted": self.fitted,
            "feature_dim": self.feature_dim,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "std": self.std.tolist() if self.std is not None else None,
            "fit_sample_counts": self.fit_sample_counts.tolist() if self.fit_sample_counts is not None else None,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> "TrainingOnlyFeatureNormalizer":
        self.eps = float(state.get("eps", 1e-6))
        self.fitted = bool(state.get("fitted", False))
        self.feature_dim = state.get("feature_dim")
        self.mean = np.asarray(state["mean"], dtype=np.float32) if state.get("mean") is not None else None
        self.std = np.asarray(state["std"], dtype=np.float32) if state.get("std") is not None else None
        counts = state.get("fit_sample_counts")
        self.fit_sample_counts = np.asarray(counts, dtype=np.int64) if counts is not None else None
        return self
