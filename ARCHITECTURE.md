# CogPerf Architecture

## Overview

CogPerf is a production-ready multimodal AI framework for cognitive performance prediction combining EEG signals and digital behavior data.

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Collection Layer                    │
├──────────────────┬──────────────────┬──────────────────────┤
│  EEG (CHB-MIT)   │  Screen Usage    │  Cognitive Tests     │
│  - MNE Loader    │  - Android/iOS   │  - Battery Scores    │
│  - EDF Parser    │  - Desktop       │  - Longitudinal      │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Preprocessing Layer                        │
├──────────────────┬──────────────────┬──────────────────────┤
│  EEG Pipeline    │  Behavior Proc   │  Data Quality        │
│  - Filtering     │  - Anonymization │  - Missing Data      │
│  - ICA/SSP       │  - Aggregation   │  - Outlier Detect   │
│  - Re-reference  │  - GDPR Comply   │  - Validation        │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Feature Extraction                         │
├──────────────────┬──────────────────┬──────────────────────┤
│  EEG Features    │  Behavior Feat   │  Temporal Patterns   │
│  - Spectral      │  - Usage Stats   │  - Time Series       │
│  - Entropy       │  - Categories    │  - Seasonality       │
│  - Connectivity  │  - Patterns      │  - Trends            │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                      Model Layer                             │
├──────────────────┬──────────────────┬──────────────────────┤
│  Neural ODE      │  Bayesian Fusion │  Meta-Learning       │
│  - Dynamics      │  - MINE          │  - MAML              │
│  - Solvers       │  - Attention     │  - Reptile           │
│  - Adjoint       │  - Uncertainty   │  - Few-Shot          │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Training Pipeline                         │
├──────────────────┬──────────────────┬──────────────────────┤
│  Optimization    │  Regularization  │  Monitoring          │
│  - AMP           │  - Dropout       │  - TensorBoard       │
│  - DDP           │  - Spectral Norm │  - W&B               │
│  - Grad Accum    │  - Weight Decay  │  - Checkpoints       │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Evaluation & XAI                           │
├──────────────────┬──────────────────┬──────────────────────┤
│  Metrics         │  Explainability  │  Clinical Valid      │
│  - ROC/AUC       │  - SHAP          │  - Bland-Altman      │
│  - Calibration   │  - LIME          │  - Subgroup Anal     │
│  - Subject-Indep │  - Attention Viz │  - Significance      │
└──────────────────┴──────────────────┴──────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Production Serving                         │
├──────────────────┬──────────────────┬──────────────────────┤
│  FastAPI         │  ONNX Runtime    │  Monitoring          │
│  - REST API      │  - <100ms        │  - Drift Detection   │
│  - Batch         │  - Optimization  │  - A/B Testing       │
│  - Async         │  - GPU Support   │  - Metrics           │
└──────────────────┴──────────────────┴──────────────────────┘
```

## Key Components

### 1. Data Layer (`cogperf.data`)
- **CHB-MIT Loader**: Robust EDF file loading with MNE
- **Screen Usage**: Multi-platform data collection with privacy
- **Data Quality**: Validation and cleaning pipelines

### 2. Preprocessing (`cogperf.preprocessing`)
- **EEG Pipeline**: Delorme & Makeig (2004) standard
- **Artifact Removal**: ICA, SSP, bad channel handling
- **Normalization**: Z-score, robust scaling

### 3. Features (`cogperf.features`)
- **EEG**: 275+ features (spectral, entropy, connectivity)
- **Behavior**: Temporal patterns, usage statistics
- **Engineered**: Domain-specific cognitive markers

### 4. Models (`cogperf.models`, `cogperf.fusion`, `cogperf.meta`)
- **Neural ODE**: Continuous-time dynamics modeling
- **Bayesian Fusion**: MINE-based multimodal integration
- **Meta-Learning**: MAML/Reptile for personalization

### 5. Training (`cogperf.training`)
- **Trainer**: Full-featured training orchestrator
- **Optimization**: AMP, DDP, gradient accumulation
- **Logging**: TensorBoard, W&B integration

### 6. Evaluation (`cogperf.evaluation`)
- **Metrics**: Comprehensive regression/classification
- **Cross-Validation**: Subject-independent, time-based
- **Clinical**: Bland-Altman, significance testing

### 7. Explainability (`cogperf.explainability`)
- **SHAP**: Global and local feature importance
- **LIME**: Instance-level explanations
- **Captum**: Neural network attribution
- **Attention**: Multimodal fusion visualization

### 8. Production (`cogperf.api`)
- **FastAPI**: RESTful API server
- **ONNX**: Optimized inference engine
- **Monitoring**: Performance tracking, drift detection

## Data Flow

1. **Ingestion**: Raw EEG (EDF) + Screen usage (JSON) → Loaders
2. **Preprocessing**: Raw signals → Clean signals (ICA, filtering)
3. **Feature Extraction**: Clean signals → Feature vectors (275+ dims)
4. **Model Training**: Features + Labels → Trained model
5. **Inference**: New features → Predictions + Uncertainty
6. **Explanation**: Predictions → SHAP values + Attention weights

## Design Principles

1. **Modularity**: Each component is independently testable
2. **Reproducibility**: Deterministic seeds, config management
3. **Scalability**: DDP-ready, batch processing, ONNX optimization
4. **Privacy**: GDPR/HIPAA compliance, anonymization
5. **Clinical Validity**: Proper evaluation, significance testing
6. **Production-Ready**: API, monitoring, Docker deployment

## Performance Targets

- **Preprocessing**: ~1-2 min per 1-hour EEG recording
- **Feature Extraction**: <10s per recording
- **Training**: ~1-2 hours for 1000 samples (GPU)
- **Inference**: <100ms per prediction (ONNX)
- **API Latency**: p95 < 150ms, p99 < 300ms

## Extensibility

The framework is designed for easy extension:

- **New Data Sources**: Implement `DataLoader` interface
- **New Features**: Register in feature extractor
- **New Models**: Inherit from base model classes
- **New Metrics**: Add to evaluation module
- **New XAI Methods**: Extend explainability analyzer
