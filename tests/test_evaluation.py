"""Tests for evaluation metrics."""
import pytest
import numpy as np
from sklearn.datasets import make_classification, make_regression

from cogperf.evaluation.metrics import Evaluator, EvaluationResults
from cogperf.utils.metrics import compute_calibration_metrics


def test_regression_evaluation():
    """Test regression evaluation metrics."""
    evaluator = Evaluator(output_dir="test_outputs")
    
    y_true = np.random.randn(100)
    y_pred = y_true + np.random.randn(100) * 0.1
    
    results = evaluator.evaluate_regression(y_true, y_pred, save_plots=False)
    
    assert results.mae is not None
    assert results.rmse is not None
    assert results.r2 is not None
    assert results.mae >= 0
    assert results.rmse >= 0


def test_classification_evaluation():
    """Test classification evaluation metrics."""
    evaluator = Evaluator(output_dir="test_outputs")
    
    y_true = np.random.randint(0, 2, 100)
    y_pred = y_true.copy()
    y_pred[np.random.choice(100, 10, replace=False)] = 1 - y_pred[np.random.choice(100, 10, replace=False)]
    
    y_pred_proba = np.zeros((100, 2))
    y_pred_proba[np.arange(100), y_pred] = 0.9
    y_pred_proba[np.arange(100), 1 - y_pred] = 0.1
    
    results = evaluator.evaluate_classification(
        y_true, y_pred, y_pred_proba, save_plots=False
    )
    
    assert results.accuracy is not None
    assert results.precision is not None
    assert results.recall is not None
    assert results.f1 is not None
    assert 0 <= results.accuracy <= 1


def test_calibration_metrics():
    """Test calibration metrics computation."""
    y_true = np.random.randint(0, 2, 100)
    y_pred_proba = np.random.rand(100)
    
    metrics = compute_calibration_metrics(y_true, y_pred_proba, n_bins=10)
    
    assert "ece" in metrics
    assert "mce" in metrics
    assert "brier" in metrics
    assert 0 <= metrics["ece"] <= 1
    assert 0 <= metrics["mce"] <= 1


def test_subject_independent_cv():
    """Test subject-independent cross-validation."""
    evaluator = Evaluator(output_dir="test_outputs")
    
    # Create synthetic data
    X, y = make_regression(n_samples=100, n_features=10, random_state=42)
    subjects = np.repeat(np.arange(10), 10)
    
    # Simple model function
    from sklearn.linear_model import Ridge
    def model_fn():
        return Ridge()
    
    results = evaluator.subject_independent_cv(X, y, subjects, model_fn, n_splits=3)
    
    assert len(results) == 3
    assert all(isinstance(r, EvaluationResults) for r in results)


def test_time_based_cv():
    """Test time-based cross-validation."""
    evaluator = Evaluator(output_dir="test_outputs")
    
    # Create synthetic data
    X, y = make_regression(n_samples=100, n_features=10, random_state=42)
    
    # Simple model function
    from sklearn.linear_model import Ridge
    def model_fn():
        return Ridge()
    
    results = evaluator.time_based_cv(X, y, model_fn, n_splits=3)
    
    assert len(results) == 3
    assert all(isinstance(r, EvaluationResults) for r in results)


def test_evaluation_results_to_dict():
    """Test EvaluationResults to_dict method."""
    results = EvaluationResults(
        mae=0.5,
        rmse=0.7,
        r2=0.85,
        accuracy=None
    )
    
    results_dict = results.to_dict()
    
    assert "mae" in results_dict
    assert "rmse" in results_dict
    assert "r2" in results_dict
    assert "accuracy" not in results_dict  # Should exclude None values
