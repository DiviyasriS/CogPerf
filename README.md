# CogPerf: Multimodal Cognitive Performance Prediction

This repository provides a production-ready, research-grade framework for multimodal cognitive performance prediction from EEG and digital behavior (screen usage), with Neural ODE dynamics, Bayesian fusion, meta-learning, and full MLOps tooling.

## Key Features
- EEG: CHB-MIT EDF ingestion with MNE, Delorme & Makeig (2004)-style preprocessing (filtering, re-referencing, ICA/SSP), robust bad-channel handling.
- Features: Extensive EEG feature extraction (spectral, entropy, time-domain, connectivity) with an extensible registry.
- Screen Usage: Adapters for Android (UsageStatsManager), iOS Screen Time exports, and desktop (ActivityWatch/RescueTime) with anonymization.
- Models: Neural ODE with solver selection, adjoint method, spectral norm, init strategies, gradient clipping.
- Fusion: Bayesian fusion with MINE mutual information estimation, uncertainty calibration (ECE/MCE), attention visualization, ablations.
- Meta-learning: MAML with clear inner/outer loops, Reptile baseline, few-shot eval.
- Training: Dataloaders with augmentation, schedulers, AMP, grad accumulation, DDP-ready, checkpoints, TB/W&B logging.
- Evaluation: Subject-independent splits, time-based CV, calibration/confusion/ROC-AUC/Bland-Altman plots.
- XAI: SHAP, LIME, Captum saliency, attention viz, feature importance, counterfactuals (DiCE).
- Production: FastAPI REST, ONNX export/serving, <100ms inference path, monitoring hooks, Docker.

## Quickstart

1. Create environment and install deps
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Minimal example: EEG preprocessing and features
```
python -m cogperf.examples.run_eeg_features \
  --data_root /path/to/chb-mit \
  --edf_glob "**/*.edf" \
  --montage "standard_1020"
```

3. Train a model (toy example)
```
python -m cogperf.training.train \
  training.experiment_name=dev_run \
  training.max_epochs=2 \
  data.chb_mit.root=/path/to/chb-mit
```

4. Serve REST API
```
uvicorn cogperf.api.server:app --reload
```

## Reproducibility
- Deterministic seeds via Hydra/OMEGACONF config in `conf/`.
- Logged configs, artifacts, and metrics (TB/W&B).
- Checkpoints versioned in `outputs/` by default.

## Datasets
- CHB-MIT dataset: https://physionet.org/content/chbmit/1.0.0/
  Place EDF files under a directory and configure `data.chb_mit.root`.

## License
For research purposes. Ensure compliance with dataset licenses and privacy regulations (GDPR/HIPAA).
