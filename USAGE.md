# CogPerf Usage Guide

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repo-url>
cd pro

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### 2. Download CHB-MIT Dataset

```bash
# Download from PhysioNet
wget -r -N -c -np https://physionet.org/files/chbmit/1.0.0/
```

### 3. Run EEG Pipeline

```bash
python -m cogperf.examples.run_eeg_pipeline \
    --data_root ./chbmit/1.0.0 \
    --output_dir ./eeg_features \
    --n_samples 10
```

### 4. Train Model

```bash
python -m cogperf.examples.train_model \
    --eeg_features ./eeg_features/features.npy \
    --targets ./targets.npy \
    --output_dir ./trained_models \
    --epochs 50
```

### 5. Start API Server

```bash
uvicorn cogperf.api.server:app --reload --port 8000
```

## Detailed Workflows

### EEG Processing Pipeline

```python
from cogperf.data.chbmit import load_chbmit
from cogperf.preprocessing.eeg import EEGPreprocConfig, preprocess_raw
from cogperf.features.eeg_features import FeatureConfig, extract_features

# Load data
raws = load_chbmit("path/to/chbmit", montage="standard_1020")

# Configure preprocessing
preproc_config = EEGPreprocConfig(
    l_freq=1.0,
    h_freq=40.0,
    notch_freq=60.0,
    ica_n_components=15
)

# Process
for raw in raws:
    raw_clean, meta = preprocess_raw(raw, preproc_config)
    features, names = extract_features(raw_clean, FeatureConfig())
```

### Screen Usage Collection

```python
from cogperf.data.screen_usage import (
    IOSScreenTimeParser,
    AndroidUsageStatsParser,
    ScreenUsageFeatureExtractor
)

# Parse iOS Screen Time export
parser = IOSScreenTimeParser(anonymize=True)
records = parser.parse_export("screentime_export.json")

# Extract features
extractor = ScreenUsageFeatureExtractor()
daily_features = extractor.extract_daily_features(records)
temporal_patterns = extractor.extract_temporal_patterns(records)
```

### Model Training

```python
import torch
from cogperf.models.neural_ode import NeuralODE, NeuralODEConfig
from cogperf.training.trainer import Trainer, TrainerConfig

# Create model
config = NeuralODEConfig(
    hidden_dim=128,
    solver="dopri5",
    use_adjoint=True,
    spectral_norm=True
)
model = NeuralODE(config, input_dim=275, output_dim=1)

# Configure training
trainer_config = TrainerConfig(
    max_epochs=100,
    learning_rate=1e-3,
    use_amp=True,
    use_tensorboard=True
)

# Train
trainer = Trainer(model, train_loader, val_loader, trainer_config)
trainer.train()
```

### Evaluation

```python
from cogperf.evaluation.metrics import Evaluator

evaluator = Evaluator(output_dir="results")

# Regression evaluation
results = evaluator.evaluate_regression(y_true, y_pred, save_plots=True)

# Subject-independent CV
from sklearn.ensemble import RandomForestRegressor
cv_results = evaluator.subject_independent_cv(
    X, y, subjects,
    model_fn=lambda: RandomForestRegressor(),
    n_splits=5
)
```

### Explainability

```python
from cogperf.explainability.xai import ExplainabilityAnalyzer

analyzer = ExplainabilityAnalyzer(output_dir="explanations")

# SHAP explanations
shap_values = analyzer.explain_with_shap(
    model, X_train, X_test,
    feature_names=feature_names,
    model_type="tree"
)

# LIME explanations
lime_exps = analyzer.explain_with_lime(
    model, X_train, X_test,
    feature_names=feature_names,
    num_samples=5
)

# Attention visualization
analyzer.visualize_attention_weights(
    attention_weights,
    modality_names=["EEG", "Behavior"]
)
```

### API Usage

```python
import requests

# Make prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "eeg_features": {
            "features": [0.1] * 275
        },
        "return_uncertainty": True
    }
)

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Uncertainty: {result['uncertainty']}")
print(f"Inference time: {result['inference_time_ms']}ms")
```

### Meta-Learning (MAML)

```python
from cogperf.meta.maml import MAML, MAMLConfig, create_few_shot_tasks
import torch.nn as nn

# Create base model
base_model = nn.Sequential(
    nn.Linear(275, 128),
    nn.ReLU(),
    nn.Linear(128, 1)
)

# Configure MAML
config = MAMLConfig(
    inner_lr=0.01,
    outer_lr=0.001,
    num_inner_steps=5
)

# Create MAML
maml = MAML(base_model, config, loss_fn=nn.MSELoss())

# Create few-shot tasks
tasks = create_few_shot_tasks(
    X, y,
    n_way=3,
    k_shot=5,
    n_query=10,
    n_tasks=100
)

# Meta-train
for epoch in range(100):
    batch_tasks = tasks[:32]
    metrics = maml.outer_loop(batch_tasks)
    print(f"Epoch {epoch}: {metrics}")
```

## Docker Deployment

```bash
# Build image
docker build -t cogperf:latest .

# Run container
docker run -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    cogperf:latest

# Or use docker-compose
docker-compose up -d
```

## Configuration Management

CogPerf uses Hydra for configuration:

```yaml
# config.yaml
data:
  chb_mit:
    root: /path/to/chbmit
    montage: standard_1020

preprocessing:
  l_freq: 1.0
  h_freq: 40.0
  ica_n_components: 15

model:
  hidden_dim: 128
  solver: dopri5

training:
  max_epochs: 100
  learning_rate: 0.001
  batch_size: 32
```

## Troubleshooting

### Common Issues

1. **MNE Installation**: If MNE fails, install system dependencies first
2. **CUDA/GPU**: Ensure PyTorch is installed with CUDA support
3. **Memory**: Use gradient accumulation for large models
4. **Slow Training**: Enable AMP and check data loading bottlenecks

### Performance Optimization

- Use ONNX for inference (5-10x speedup)
- Enable mixed precision training (AMP)
- Use DataLoader with num_workers > 0
- Profile with PyTorch profiler

## Best Practices

1. **Always set random seeds** for reproducibility
2. **Use subject-independent CV** for realistic evaluation
3. **Monitor calibration** not just accuracy
4. **Save checkpoints regularly** during training
5. **Log everything** to TensorBoard/W&B
6. **Validate on held-out test set** only once
7. **Document hyperparameters** and results
