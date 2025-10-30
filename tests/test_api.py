"""Tests for FastAPI server."""
import pytest
from fastapi.testclient import TestClient
import numpy as np

from cogperf.api.server import app


client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "uptime_seconds" in data


def test_metrics_endpoint():
    """Test metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "request_count" in data


def test_predict_without_model():
    """Test prediction without loaded model."""
    request_data = {
        "eeg_features": {
            "features": [0.1] * 100
        }
    }
    
    response = client.post("/predict", json=request_data)
    # Should return 503 if no model is loaded
    assert response.status_code in [200, 503]


def test_predict_request_validation():
    """Test prediction request validation."""
    # Invalid request (missing features)
    response = client.post("/predict", json={})
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_batch_predict():
    """Test batch prediction endpoint."""
    requests = [
        {
            "eeg_features": {
                "features": [0.1] * 100
            }
        }
        for _ in range(3)
    ]
    
    response = client.post("/batch_predict", json=requests)
    assert response.status_code in [200, 503]
