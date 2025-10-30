"""Calibration and evaluation metrics.

Implements:
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Brier Score
"""
from __future__ import annotations

import numpy as np
from typing import Tuple


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10
) -> dict[str, float]:
    """Compute ECE and MCE for binary or multiclass classification.
    
    Args:
        y_true: Ground truth labels (N,)
        y_pred_proba: Predicted probabilities (N,) for binary or (N, C) for multiclass
        n_bins: Number of bins for calibration
        
    Returns:
        Dictionary with ECE, MCE, and Brier score
    """
    if y_pred_proba.ndim == 1:
        # Binary case
        confidences = y_pred_proba
        predictions = (y_pred_proba > 0.5).astype(int)
        accuracies = (predictions == y_true).astype(float)
    else:
        # Multiclass case
        confidences = np.max(y_pred_proba, axis=1)
        predictions = np.argmax(y_pred_proba, axis=1)
        accuracies = (predictions == y_true).astype(float)
    
    # Bin confidences
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    mce = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
    
    # Brier score
    if y_pred_proba.ndim == 1:
        brier = np.mean((y_pred_proba - y_true) ** 2)
    else:
        # One-hot encode y_true
        y_true_onehot = np.zeros_like(y_pred_proba)
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        brier = np.mean(np.sum((y_pred_proba - y_true_onehot) ** 2, axis=1))
    
    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier": float(brier)
    }


__all__ = ["compute_calibration_metrics"]
