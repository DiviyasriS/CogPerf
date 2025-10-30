"""Tests for model modules."""
import pytest
import torch
import torch.nn as nn

from cogperf.models.neural_ode import NeuralODE, NeuralODEConfig
from cogperf.fusion.mine import BayesianFusion, MINEConfig
from cogperf.meta.maml import MAML, Reptile, MAMLConfig, Task, create_few_shot_tasks


def test_neural_ode_forward():
    """Test Neural ODE forward pass."""
    config = NeuralODEConfig(
        hidden_dim=32,
        num_layers=2,
        solver="dopri5",
        use_adjoint=True
    )
    
    model = NeuralODE(config, input_dim=10, output_dim=1)
    
    x = torch.randn(4, 10)
    output = model(x)
    
    assert output.shape == (4, 1)
    assert not torch.isnan(output).any()


def test_neural_ode_solvers():
    """Test different ODE solvers."""
    solvers = ["dopri5", "rk4", "euler"]
    
    for solver in solvers:
        config = NeuralODEConfig(
            hidden_dim=16,
            num_layers=2,
            solver=solver
        )
        
        model = NeuralODE(config, input_dim=5, output_dim=1)
        x = torch.randn(2, 5)
        output = model(x)
        
        assert output.shape == (2, 1)


def test_neural_ode_nfe():
    """Test NFE (number of function evaluations) tracking."""
    config = NeuralODEConfig(hidden_dim=16, num_layers=2)
    model = NeuralODE(config, input_dim=5, output_dim=1)
    
    x = torch.randn(2, 5)
    _ = model(x)
    
    nfe = model.get_nfe()
    assert nfe > 0


def test_bayesian_fusion():
    """Test Bayesian fusion module."""
    mine_config = MINEConfig(hidden_dim=32)
    fusion = BayesianFusion(eeg_dim=20, behavior_dim=10, hidden_dim=32, mine_config=mine_config)
    
    eeg_features = torch.randn(4, 20)
    behavior_features = torch.randn(4, 10)
    
    output = fusion(eeg_features, behavior_features)
    
    assert "fused" in output
    assert "attention_weights" in output
    assert "uncertainty" in output
    assert output["fused"].shape == (4, 32)
    assert output["attention_weights"].shape == (4, 2)


def test_mine_training():
    """Test MINE training step."""
    mine_config = MINEConfig(hidden_dim=32)
    fusion = BayesianFusion(eeg_dim=20, behavior_dim=10, hidden_dim=32, mine_config=mine_config)
    
    optimizer = torch.optim.Adam(fusion.mine.parameters(), lr=1e-3)
    
    eeg_features = torch.randn(8, 20)
    behavior_features = torch.randn(8, 10)
    
    mi_estimate = fusion.train_mine(eeg_features, behavior_features, optimizer)
    
    assert isinstance(mi_estimate, float)


def test_maml_initialization():
    """Test MAML initialization."""
    base_model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2)
    )
    
    config = MAMLConfig(inner_lr=0.01, outer_lr=0.001, num_inner_steps=5)
    loss_fn = nn.CrossEntropyLoss()
    
    maml = MAML(base_model, config, loss_fn)
    
    assert maml is not None


def test_maml_inner_loop():
    """Test MAML inner loop adaptation."""
    base_model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2)
    )
    
    config = MAMLConfig(inner_lr=0.01, num_inner_steps=3)
    loss_fn = nn.CrossEntropyLoss()
    
    maml = MAML(base_model, config, loss_fn)
    
    # Create a simple task
    task = Task(
        support_x=torch.randn(10, 10),
        support_y=torch.randint(0, 2, (10,)),
        query_x=torch.randn(5, 10),
        query_y=torch.randint(0, 2, (5,))
    )
    
    adapted_params, support_loss = maml.inner_loop(task)
    
    assert len(adapted_params) > 0
    assert isinstance(support_loss, float)


def test_reptile():
    """Test Reptile meta-learning."""
    base_model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2)
    )
    
    reptile = Reptile(base_model, inner_lr=0.01, outer_lr=0.001, num_inner_steps=5)
    
    task = Task(
        support_x=torch.randn(10, 10),
        support_y=torch.randint(0, 2, (10,)),
        query_x=torch.randn(5, 10),
        query_y=torch.randint(0, 2, (5,))
    )
    
    loss = reptile.adapt_and_update(task)
    
    assert isinstance(loss, float)


def test_create_few_shot_tasks():
    """Test few-shot task creation."""
    X = torch.randn(100, 10)
    y = torch.randint(0, 5, (100,))
    
    tasks = create_few_shot_tasks(X, y, n_way=3, k_shot=5, n_query=10, n_tasks=5)
    
    assert len(tasks) == 5
    
    for task in tasks:
        assert task.support_x.shape[0] == 3 * 5  # n_way * k_shot
        assert task.query_x.shape[0] == 3 * 10  # n_way * n_query
