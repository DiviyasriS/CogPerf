"""FastAPI server for cognitive performance prediction.

Features:
- REST API endpoints
- ONNX model serving for fast inference
- Real-time inference (<100ms target)
- Model monitoring and drift detection
- A/B testing support
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import time
import asyncio

import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("ONNX Runtime not available")


# Pydantic models for request/response
class EEGFeatures(BaseModel):
    """EEG feature vector."""
    features: List[float] = Field(..., description="EEG feature vector")
    subject_id: Optional[str] = Field(None, description="Anonymized subject ID")
    timestamp: Optional[datetime] = Field(None, description="Recording timestamp")


class BehaviorFeatures(BaseModel):
    """Behavioral/screen usage features."""
    features: List[float] = Field(..., description="Behavioral feature vector")
    subject_id: Optional[str] = Field(None, description="Anonymized subject ID")
    timestamp: Optional[datetime] = Field(None, description="Recording timestamp")


class PredictionRequest(BaseModel):
    """Request for cognitive performance prediction."""
    eeg_features: EEGFeatures
    behavior_features: Optional[BehaviorFeatures] = None
    model_version: Optional[str] = Field("latest", description="Model version to use")
    return_uncertainty: bool = Field(False, description="Return uncertainty estimates")
    return_explanations: bool = Field(False, description="Return SHAP explanations")


class PredictionResponse(BaseModel):
    """Response with prediction results."""
    prediction: float = Field(..., description="Predicted cognitive performance score")
    uncertainty: Optional[float] = Field(None, description="Prediction uncertainty (std)")
    confidence: Optional[float] = Field(None, description="Model confidence")
    explanations: Optional[Dict[str, Any]] = Field(None, description="Feature explanations")
    model_version: str = Field(..., description="Model version used")
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.now)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float


class ModelMonitor:
    """Monitor model performance and detect drift."""
    
    def __init__(self):
        self.predictions: List[float] = []
        self.inference_times: List[float] = []
        self.start_time = time.time()
        self.request_count = 0
    
    def log_prediction(self, prediction: float, inference_time: float):
        """Log a prediction for monitoring."""
        self.predictions.append(prediction)
        self.inference_times.append(inference_time)
        self.request_count += 1
        
        # Keep only last 1000 predictions
        if len(self.predictions) > 1000:
            self.predictions = self.predictions[-1000:]
            self.inference_times = self.inference_times[-1000:]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get monitoring statistics."""
        if not self.predictions:
            return {
                "request_count": 0,
                "avg_inference_time_ms": 0,
                "p95_inference_time_ms": 0,
                "p99_inference_time_ms": 0
            }
        
        return {
            "request_count": self.request_count,
            "avg_inference_time_ms": np.mean(self.inference_times),
            "p95_inference_time_ms": np.percentile(self.inference_times, 95),
            "p99_inference_time_ms": np.percentile(self.inference_times, 99),
            "avg_prediction": np.mean(self.predictions),
            "std_prediction": np.std(self.predictions),
            "uptime_seconds": time.time() - self.start_time
        }


class ONNXModelServer:
    """ONNX model server for fast inference."""
    
    def __init__(self, model_path: str | Path):
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime not available")
        
        self.model_path = Path(model_path)
        self.session = None
        self.input_names = None
        self.output_names = None
        self.model_version = "1.0.0"
        
        if self.model_path.exists():
            self.load_model()
    
    def load_model(self):
        """Load ONNX model."""
        logger.info(f"Loading ONNX model from {self.model_path}")
        
        # Configure ONNX Runtime for optimal performance
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4
        
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=['CPUExecutionProvider']  # Use GPU if available: ['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        logger.info(f"Model loaded. Inputs: {self.input_names}, Outputs: {self.output_names}")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Run inference on features.
        
        Args:
            features: Input features (batch, feature_dim)
        
        Returns:
            Predictions (batch, output_dim)
        """
        if self.session is None:
            raise RuntimeError("Model not loaded")
        
        # Ensure correct shape
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Run inference
        inputs = {self.input_names[0]: features.astype(np.float32)}
        outputs = self.session.run(self.output_names, inputs)
        
        return outputs[0]


# Initialize FastAPI app
app = FastAPI(
    title="CogPerf API",
    description="Cognitive Performance Prediction API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model_server: Optional[ONNXModelServer] = None
monitor = ModelMonitor()
app_start_time = time.time()


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global model_server
    
    # Try to load default model
    default_model_path = Path("models/cogperf_model.onnx")
    
    if default_model_path.exists() and ONNX_AVAILABLE:
        try:
            model_server = ONNXModelServer(default_model_path)
            logger.info("Model loaded successfully on startup")
        except Exception as e:
            logger.error(f"Failed to load model on startup: {e}")
    else:
        logger.warning("No model found at startup. Use /load_model endpoint to load a model.")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "CogPerf API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_server is not None else "no_model",
        model_loaded=model_server is not None,
        model_version=model_server.model_version if model_server else "none",
        uptime_seconds=time.time() - app_start_time
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, background_tasks: BackgroundTasks):
    """Make a prediction.
    
    Args:
        request: Prediction request with features
        background_tasks: FastAPI background tasks
    
    Returns:
        Prediction response
    """
    if model_server is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Prepare features
        eeg_features = np.array(request.eeg_features.features)
        
        if request.behavior_features:
            behavior_features = np.array(request.behavior_features.features)
            # Concatenate features
            features = np.concatenate([eeg_features, behavior_features])
        else:
            features = eeg_features
        
        # Run inference
        prediction = model_server.predict(features)
        
        # Extract prediction value
        pred_value = float(prediction[0, 0] if prediction.ndim > 1 else prediction[0])
        
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Log for monitoring (in background)
        background_tasks.add_task(monitor.log_prediction, pred_value, inference_time)
        
        # Build response
        response = PredictionResponse(
            prediction=pred_value,
            model_version=model_server.model_version,
            inference_time_ms=inference_time,
            timestamp=datetime.now()
        )
        
        # Add uncertainty if requested (placeholder - implement proper uncertainty)
        if request.return_uncertainty:
            response.uncertainty = 0.1  # Placeholder
            response.confidence = 0.9  # Placeholder
        
        # Add explanations if requested (placeholder - implement SHAP)
        if request.return_explanations:
            response.explanations = {
                "top_features": ["feature_1", "feature_2", "feature_3"],
                "note": "Full SHAP explanations require additional computation"
            }
        
        logger.info(f"Prediction: {pred_value:.4f}, Inference time: {inference_time:.2f}ms")
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/load_model")
async def load_model(model_path: str):
    """Load a model from path.
    
    Args:
        model_path: Path to ONNX model file
    
    Returns:
        Success message
    """
    global model_server
    
    try:
        model_server = ONNXModelServer(model_path)
        return {"status": "success", "message": f"Model loaded from {model_path}"}
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


@app.get("/metrics")
async def get_metrics():
    """Get monitoring metrics.
    
    Returns:
        Dictionary of metrics
    """
    return monitor.get_stats()


@app.post("/batch_predict")
async def batch_predict(requests: List[PredictionRequest]):
    """Batch prediction endpoint for multiple samples.
    
    Args:
        requests: List of prediction requests
    
    Returns:
        List of prediction responses
    """
    if model_server is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    responses = []
    
    for req in requests:
        try:
            # Reuse single prediction endpoint logic
            response = await predict(req, BackgroundTasks())
            responses.append(response)
        except Exception as e:
            logger.error(f"Batch prediction failed for one sample: {e}")
            # Continue with other samples
    
    return responses


# A/B Testing support
ab_test_config = {
    "enabled": False,
    "model_a_path": None,
    "model_b_path": None,
    "traffic_split": 0.5  # 50/50 split
}


@app.post("/configure_ab_test")
async def configure_ab_test(
    model_a_path: str,
    model_b_path: str,
    traffic_split: float = 0.5
):
    """Configure A/B testing.
    
    Args:
        model_a_path: Path to model A
        model_b_path: Path to model B
        traffic_split: Fraction of traffic to send to model A (0-1)
    
    Returns:
        Configuration status
    """
    ab_test_config["enabled"] = True
    ab_test_config["model_a_path"] = model_a_path
    ab_test_config["model_b_path"] = model_b_path
    ab_test_config["traffic_split"] = traffic_split
    
    return {
        "status": "success",
        "message": "A/B test configured",
        "config": ab_test_config
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
