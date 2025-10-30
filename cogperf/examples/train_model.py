"""Example: Train a complete cognitive performance prediction model.

Usage:
    python -m cogperf.examples.train_model \
        --eeg_features ./eeg_features/features.npy \
        --targets ./targets.npy \
        --output_dir ./trained_models
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from loguru import logger

from cogperf.models.neural_ode import NeuralODE, NeuralODEConfig
from cogperf.fusion.mine import BayesianFusion, MINEConfig
from cogperf.training.trainer import Trainer, TrainerConfig
from cogperf.utils.logging import setup_logging
from cogperf.utils.seed import set_seed


class CognitivePerformanceModel(nn.Module):
    """Complete model with Neural ODE and Bayesian fusion."""
    
    def __init__(self, eeg_dim: int, behavior_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # Neural ODE for temporal dynamics
        ode_config = NeuralODEConfig(
            hidden_dim=hidden_dim,
            num_layers=3,
            solver="dopri5",
            use_adjoint=True,
            spectral_norm=True
        )
        
        self.eeg_ode = NeuralODE(ode_config, eeg_dim, hidden_dim)
        
        if behavior_dim > 0:
            self.behavior_encoder = nn.Sequential(
                nn.Linear(behavior_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            
            # Bayesian fusion
            mine_config = MINEConfig(hidden_dim=hidden_dim)
            self.fusion = BayesianFusion(hidden_dim, hidden_dim, hidden_dim, mine_config)
            
            # Final predictor
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1)
            )
        else:
            self.behavior_encoder = None
            self.fusion = None
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1)
            )
    
    def forward(self, eeg_features, behavior_features=None):
        # Process EEG through Neural ODE
        eeg_h = self.eeg_ode(eeg_features)
        
        if behavior_features is not None and self.behavior_encoder is not None:
            # Process behavior features
            behavior_h = self.behavior_encoder(behavior_features)
            
            # Fuse modalities
            fusion_output = self.fusion(eeg_h, behavior_h)
            fused = fusion_output["fused"]
            
            # Predict
            output = self.predictor(fused)
        else:
            output = self.predictor(eeg_h)
        
        return output


def main():
    parser = argparse.ArgumentParser(description="Train cognitive performance model")
    parser.add_argument("--eeg_features", type=str, required=True, help="Path to EEG features")
    parser.add_argument("--behavior_features", type=str, default=None, help="Path to behavior features")
    parser.add_argument("--targets", type=str, required=True, help="Path to target values")
    parser.add_argument("--output_dir", type=str, default="./trained_models", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    # Setup
    setup_logging()
    set_seed(args.seed)
    logger.info("Starting model training")
    
    # Load data
    logger.info("Loading data")
    eeg_features = np.load(args.eeg_features)
    targets = np.load(args.targets)
    
    behavior_features = None
    if args.behavior_features:
        behavior_features = np.load(args.behavior_features)
    
    logger.info(f"EEG features shape: {eeg_features.shape}")
    if behavior_features is not None:
        logger.info(f"Behavior features shape: {behavior_features.shape}")
    logger.info(f"Targets shape: {targets.shape}")
    
    # Convert to tensors
    eeg_tensor = torch.tensor(eeg_features, dtype=torch.float32)
    targets_tensor = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)
    
    if behavior_features is not None:
        behavior_tensor = torch.tensor(behavior_features, dtype=torch.float32)
    else:
        behavior_tensor = torch.zeros(len(eeg_tensor), 1)
    
    # Create datasets
    train_size = int(0.8 * len(eeg_tensor))
    
    train_dataset = TensorDataset(
        eeg_tensor[:train_size],
        behavior_tensor[:train_size],
        targets_tensor[:train_size]
    )
    
    val_dataset = TensorDataset(
        eeg_tensor[train_size:],
        behavior_tensor[train_size:],
        targets_tensor[train_size:]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    logger.info("Creating model")
    model = CognitivePerformanceModel(
        eeg_dim=eeg_features.shape[1],
        behavior_dim=behavior_features.shape[1] if behavior_features is not None else 0,
        hidden_dim=128
    )
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training configuration
    trainer_config = TrainerConfig(
        max_epochs=args.epochs,
        learning_rate=1e-3,
        use_amp=True,
        use_cosine_schedule=True,
        warmup_epochs=5,
        checkpoint_dir=args.output_dir,
        save_every_n_epochs=10,
        use_tensorboard=True,
        experiment_name="cogperf_training"
    )
    
    # Custom loss function that handles tuple inputs
    def custom_loss(outputs, batch):
        if isinstance(batch, (tuple, list)):
            targets = batch[2] if len(batch) > 2 else batch[1]
        else:
            targets = batch
        return nn.MSELoss()(outputs, targets)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config,
        loss_fn=custom_loss
    )
    
    # Train
    logger.info("Starting training")
    results = trainer.train()
    
    logger.info(f"Training completed. Best val loss: {results['best_val_loss']:.4f}")
    
    # Export to ONNX
    logger.info("Exporting to ONNX")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dummy_eeg = torch.randn(1, eeg_features.shape[1])
    dummy_behavior = torch.randn(1, behavior_features.shape[1] if behavior_features is not None else 1)
    
    onnx_path = output_dir / "cogperf_model.onnx"
    
    try:
        torch.onnx.export(
            model,
            (dummy_eeg, dummy_behavior),
            onnx_path,
            input_names=["eeg_features", "behavior_features"],
            output_names=["prediction"],
            dynamic_axes={
                "eeg_features": {0: "batch_size"},
                "behavior_features": {0: "batch_size"},
                "prediction": {0: "batch_size"}
            }
        )
        logger.info(f"Model exported to {onnx_path}")
    except Exception as e:
        logger.error(f"ONNX export failed: {e}")
    
    logger.info("Training pipeline completed")


if __name__ == "__main__":
    main()
