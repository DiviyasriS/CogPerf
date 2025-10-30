"""Comprehensive evaluation metrics for cognitive performance prediction.

Includes:
- Subject-independent evaluation
- Time-based cross-validation
- Calibration plots
- Confusion matrices
- ROC curves and AUC
- Bland-Altman plots for clinical validation
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from loguru import logger


@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    # Regression metrics
    mae: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    
    # Classification metrics
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    auc_roc: Optional[float] = None
    
    # Calibration metrics
    ece: Optional[float] = None
    mce: Optional[float] = None
    brier: Optional[float] = None
    
    # Clinical metrics
    bland_altman_bias: Optional[float] = None
    bland_altman_loa: Optional[Tuple[float, float]] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


class Evaluator:
    """Comprehensive evaluator for cognitive performance models."""
    
    def __init__(self, output_dir: str | Path = "evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Evaluator initialized with output_dir={self.output_dir}")
    
    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_plots: bool = True
    ) -> EvaluationResults:
        """Evaluate regression predictions.
        
        Args:
            y_true: Ground truth values
            y_pred: Predicted values
            save_plots: Whether to save visualization plots
        
        Returns:
            EvaluationResults with regression metrics
        """
        results = EvaluationResults()
        
        # Compute metrics
        results.mae = float(mean_absolute_error(y_true, y_pred))
        results.rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        results.r2 = float(r2_score(y_true, y_pred))
        
        logger.info(f"Regression metrics - MAE: {results.mae:.4f}, "
                   f"RMSE: {results.rmse:.4f}, R²: {results.r2:.4f}")
        
        if save_plots:
            self._plot_regression_results(y_true, y_pred)
            self._plot_bland_altman(y_true, y_pred, results)
        
        return results
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
        save_plots: bool = True
    ) -> EvaluationResults:
        """Evaluate classification predictions.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for AUC and calibration)
            class_names: Names of classes for visualization
            save_plots: Whether to save visualization plots
        
        Returns:
            EvaluationResults with classification metrics
        """
        results = EvaluationResults()
        
        # Basic metrics
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        results.accuracy = float(accuracy_score(y_true, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        results.precision = float(precision)
        results.recall = float(recall)
        results.f1 = float(f1)
        
        logger.info(f"Classification metrics - Accuracy: {results.accuracy:.4f}, "
                   f"F1: {results.f1:.4f}")
        
        # ROC-AUC (for binary or with probabilities)
        if y_pred_proba is not None:
            if len(np.unique(y_true)) == 2:
                # Binary classification
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba)
                results.auc_roc = float(auc(fpr, tpr))
                
                if save_plots:
                    self._plot_roc_curve(fpr, tpr, results.auc_roc)
            
            # Calibration metrics
            from cogperf.utils.metrics import compute_calibration_metrics
            cal_metrics = compute_calibration_metrics(y_true, y_pred_proba)
            results.ece = cal_metrics["ece"]
            results.mce = cal_metrics["mce"]
            results.brier = cal_metrics["brier"]
            
            if save_plots:
                self._plot_calibration(y_true, y_pred_proba)
        
        if save_plots:
            self._plot_confusion_matrix(y_true, y_pred, class_names)
        
        return results
    
    def subject_independent_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        subjects: np.ndarray,
        model_fn: callable,
        n_splits: int = 5
    ) -> List[EvaluationResults]:
        """Perform subject-independent cross-validation.
        
        Args:
            X: Features
            y: Targets
            subjects: Subject IDs for grouping
            model_fn: Function that returns a new model instance
            n_splits: Number of CV folds
        
        Returns:
            List of EvaluationResults for each fold
        """
        gkf = GroupKFold(n_splits=n_splits)
        results = []
        
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, subjects)):
            logger.info(f"Subject-independent CV - Fold {fold + 1}/{n_splits}")
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train model
            model = model_fn()
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Evaluate
            if len(np.unique(y)) > 10:  # Regression
                fold_results = self.evaluate_regression(y_test, y_pred, save_plots=False)
            else:  # Classification
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                fold_results = self.evaluate_classification(
                    y_test, y_pred, y_pred_proba, save_plots=False
                )
            
            results.append(fold_results)
        
        # Log average results
        self._log_cv_results(results)
        
        return results
    
    def time_based_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_fn: callable,
        n_splits: int = 5
    ) -> List[EvaluationResults]:
        """Perform time-based cross-validation.
        
        Args:
            X: Features (assumed to be temporally ordered)
            y: Targets
            model_fn: Function that returns a new model instance
            n_splits: Number of CV splits
        
        Returns:
            List of EvaluationResults for each split
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = []
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            logger.info(f"Time-based CV - Fold {fold + 1}/{n_splits}")
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train model
            model = model_fn()
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Evaluate
            if len(np.unique(y)) > 10:  # Regression
                fold_results = self.evaluate_regression(y_test, y_pred, save_plots=False)
            else:  # Classification
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                fold_results = self.evaluate_classification(
                    y_test, y_pred, y_pred_proba, save_plots=False
                )
            
            results.append(fold_results)
        
        self._log_cv_results(results)
        
        return results
    
    def _plot_regression_results(self, y_true: np.ndarray, y_pred: np.ndarray):
        """Plot regression predictions vs ground truth."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.scatter(y_true, y_pred, alpha=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
        
        ax.set_xlabel('True Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title('Regression: Predicted vs True')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'regression_scatter.png', dpi=300)
        plt.close()
        
        logger.info(f"Saved regression scatter plot to {self.output_dir / 'regression_scatter.png'}")
    
    def _plot_bland_altman(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        results: EvaluationResults
    ):
        """Plot Bland-Altman plot for clinical validation."""
        mean = (y_true + y_pred) / 2
        diff = y_true - y_pred
        
        bias = np.mean(diff)
        std_diff = np.std(diff)
        loa = (bias - 1.96 * std_diff, bias + 1.96 * std_diff)
        
        results.bland_altman_bias = float(bias)
        results.bland_altman_loa = (float(loa[0]), float(loa[1]))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(mean, diff, alpha=0.5)
        ax.axhline(bias, color='red', linestyle='--', label=f'Bias: {bias:.3f}')
        ax.axhline(loa[0], color='gray', linestyle='--', label=f'Lower LoA: {loa[0]:.3f}')
        ax.axhline(loa[1], color='gray', linestyle='--', label=f'Upper LoA: {loa[1]:.3f}')
        
        ax.set_xlabel('Mean of True and Predicted')
        ax.set_ylabel('Difference (True - Predicted)')
        ax.set_title('Bland-Altman Plot')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'bland_altman.png', dpi=300)
        plt.close()
        
        logger.info(f"Saved Bland-Altman plot to {self.output_dir / 'bland_altman.png'}")
    
    def _plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None
    ):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names or 'auto',
            yticklabels=class_names or 'auto',
            ax=ax
        )
        
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'confusion_matrix.png', dpi=300)
        plt.close()
        
        logger.info(f"Saved confusion matrix to {self.output_dir / 'confusion_matrix.png'}")
    
    def _plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, auc_score: float):
        """Plot ROC curve."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random classifier')
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'roc_curve.png', dpi=300)
        plt.close()
        
        logger.info(f"Saved ROC curve to {self.output_dir / 'roc_curve.png'}")
    
    def _plot_calibration(self, y_true: np.ndarray, y_pred_proba: np.ndarray, n_bins: int = 10):
        """Plot calibration curve."""
        if y_pred_proba.ndim == 1:
            confidences = y_pred_proba
            predictions = (y_pred_proba > 0.5).astype(int)
        else:
            confidences = np.max(y_pred_proba, axis=1)
            predictions = np.argmax(y_pred_proba, axis=1)
        
        accuracies = (predictions == y_true).astype(float)
        
        # Bin confidences
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        bin_confidences = []
        bin_accuracies = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            if in_bin.sum() > 0:
                bin_confidences.append(confidences[in_bin].mean())
                bin_accuracies.append(accuracies[in_bin].mean())
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.plot(bin_confidences, bin_accuracies, 'o-', label='Model')
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Accuracy')
        ax.set_title('Calibration Plot')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'calibration_plot.png', dpi=300)
        plt.close()
        
        logger.info(f"Saved calibration plot to {self.output_dir / 'calibration_plot.png'}")
    
    def _log_cv_results(self, results: List[EvaluationResults]):
        """Log average cross-validation results."""
        metrics_dict = {}
        for result in results:
            for key, value in result.to_dict().items():
                if key not in metrics_dict:
                    metrics_dict[key] = []
                metrics_dict[key].append(value)
        
        logger.info("Cross-validation results (mean ± std):")
        for key, values in metrics_dict.items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            logger.info(f"  {key}: {mean_val:.4f} ± {std_val:.4f}")


__all__ = ["Evaluator", "EvaluationResults"]
