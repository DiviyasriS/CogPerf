"""Explainability (XAI) module with multiple interpretation methods.

Includes:
- SHAP (TreeExplainer, DeepExplainer)
- LIME explanations
- Captum saliency maps
- Attention weight visualization
- Feature importance rankings
- Counterfactual explanations (DiCE)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, List, Tuple, Any
import warnings

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger

# SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Install with: pip install shap")

# LIME
try:
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    warnings.warn("LIME not available. Install with: pip install lime")

# Captum
try:
    from captum.attr import (
        IntegratedGradients,
        Saliency,
        GradientShap,
        DeepLift
    )
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    warnings.warn("Captum not available. Install with: pip install captum")

# DiCE
try:
    import dice_ml
    DICE_AVAILABLE = True
except ImportError:
    DICE_AVAILABLE = False
    warnings.warn("DiCE not available. Install with: pip install dice-ml")


class ExplainabilityAnalyzer:
    """Comprehensive explainability analyzer for cognitive performance models."""
    
    def __init__(self, output_dir: str | Path = "explainability_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ExplainabilityAnalyzer initialized with output_dir={self.output_dir}")
    
    def explain_with_shap(
        self,
        model: Any,
        X_train: np.ndarray,
        X_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        model_type: str = "tree",
        max_display: int = 20
    ) -> Optional[np.ndarray]:
        """Generate SHAP explanations.
        
        Args:
            model: Trained model (sklearn or PyTorch)
            X_train: Training data for background
            X_test: Test data to explain
            feature_names: Names of features
            model_type: 'tree' for tree-based models, 'deep' for neural networks
            max_display: Maximum features to display
        
        Returns:
            SHAP values array
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available")
            return None
        
        logger.info(f"Computing SHAP explanations with {model_type} explainer")
        
        try:
            if model_type == "tree":
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
            elif model_type == "deep":
                # For deep learning models
                background = X_train[np.random.choice(X_train.shape[0], 100, replace=False)]
                explainer = shap.DeepExplainer(model, torch.tensor(background, dtype=torch.float32))
                shap_values = explainer.shap_values(torch.tensor(X_test, dtype=torch.float32))
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
                if isinstance(shap_values, torch.Tensor):
                    shap_values = shap_values.cpu().numpy()
            else:
                # Kernel explainer (model-agnostic but slower)
                background = shap.sample(X_train, 100)
                explainer = shap.KernelExplainer(model.predict, background)
                shap_values = explainer.shap_values(X_test)
            
            # Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values,
                X_test,
                feature_names=feature_names,
                max_display=max_display,
                show=False
            )
            plt.tight_layout()
            plt.savefig(self.output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Feature importance
            if feature_names is not None:
                importance = np.abs(shap_values).mean(axis=0)
                self._plot_feature_importance(importance, feature_names, "SHAP")
            
            logger.info(f"SHAP explanations saved to {self.output_dir}")
            return shap_values
            
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return None
    
    def explain_with_lime(
        self,
        model: Any,
        X_train: np.ndarray,
        X_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        num_samples: int = 5,
        num_features: int = 10
    ) -> List[Any]:
        """Generate LIME explanations.
        
        Args:
            model: Trained model with predict_proba method
            X_train: Training data for background
            X_test: Test data to explain
            feature_names: Names of features
            num_samples: Number of test samples to explain
            num_features: Number of features to show per explanation
        
        Returns:
            List of LIME explanations
        """
        if not LIME_AVAILABLE:
            logger.warning("LIME not available")
            return []
        
        logger.info(f"Computing LIME explanations for {num_samples} samples")
        
        try:
            # Create LIME explainer
            explainer = lime_tabular.LimeTabularExplainer(
                X_train,
                feature_names=feature_names,
                mode='regression' if not hasattr(model, 'predict_proba') else 'classification',
                discretize_continuous=True
            )
            
            explanations = []
            
            for i in range(min(num_samples, len(X_test))):
                if hasattr(model, 'predict_proba'):
                    exp = explainer.explain_instance(
                        X_test[i],
                        model.predict_proba,
                        num_features=num_features
                    )
                else:
                    exp = explainer.explain_instance(
                        X_test[i],
                        model.predict,
                        num_features=num_features
                    )
                
                explanations.append(exp)
                
                # Save explanation
                fig = exp.as_pyplot_figure()
                plt.tight_layout()
                plt.savefig(self.output_dir / f'lime_explanation_{i}.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            logger.info(f"LIME explanations saved to {self.output_dir}")
            return explanations
            
        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return []
    
    def explain_with_captum(
        self,
        model: nn.Module,
        X_test: torch.Tensor,
        method: str = "integrated_gradients",
        feature_names: Optional[List[str]] = None
    ) -> Optional[torch.Tensor]:
        """Generate Captum-based explanations for PyTorch models.
        
        Args:
            model: PyTorch model
            X_test: Test data tensor
            method: Attribution method ('integrated_gradients', 'saliency', 'gradient_shap', 'deeplift')
            feature_names: Names of features
        
        Returns:
            Attribution tensor
        """
        if not CAPTUM_AVAILABLE:
            logger.warning("Captum not available")
            return None
        
        logger.info(f"Computing Captum explanations with {method}")
        
        try:
            model.eval()
            
            # Select attribution method
            if method == "integrated_gradients":
                attr_method = IntegratedGradients(model)
            elif method == "saliency":
                attr_method = Saliency(model)
            elif method == "gradient_shap":
                attr_method = GradientShap(model)
            elif method == "deeplift":
                attr_method = DeepLift(model)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Compute attributions
            X_test = X_test.requires_grad_(True)
            attributions = attr_method.attribute(X_test)
            
            # Visualize
            attr_np = attributions.detach().cpu().numpy()
            
            # Plot average attribution magnitude
            avg_attr = np.abs(attr_np).mean(axis=0)
            
            if feature_names is not None:
                self._plot_feature_importance(avg_attr, feature_names, method)
            
            # Saliency map for first few samples
            fig, axes = plt.subplots(min(5, len(X_test)), 1, figsize=(12, 3 * min(5, len(X_test))))
            if not isinstance(axes, np.ndarray):
                axes = [axes]
            
            for i, ax in enumerate(axes):
                if i >= len(X_test):
                    break
                ax.bar(range(len(attr_np[i])), attr_np[i])
                ax.set_title(f'Sample {i} Attribution')
                ax.set_xlabel('Feature Index')
                ax.set_ylabel('Attribution')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / f'captum_{method}_saliency.png', dpi=300)
            plt.close()
            
            logger.info(f"Captum explanations saved to {self.output_dir}")
            return attributions
            
        except Exception as e:
            logger.error(f"Captum explanation failed: {e}")
            return None
    
    def visualize_attention_weights(
        self,
        attention_weights: torch.Tensor,
        modality_names: Optional[List[str]] = None,
        sample_indices: Optional[List[int]] = None
    ):
        """Visualize attention weights from fusion module.
        
        Args:
            attention_weights: Attention weights tensor (batch, num_modalities)
            modality_names: Names of modalities
            sample_indices: Specific samples to visualize
        """
        logger.info("Visualizing attention weights")
        
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        if modality_names is None:
            modality_names = [f"Modality {i}" for i in range(attention_weights.shape[1])]
        
        if sample_indices is None:
            sample_indices = list(range(min(10, len(attention_weights))))
        
        # Heatmap of attention weights
        fig, ax = plt.subplots(figsize=(10, max(6, len(sample_indices) * 0.5)))
        
        sns.heatmap(
            attention_weights[sample_indices],
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            xticklabels=modality_names,
            yticklabels=[f"Sample {i}" for i in sample_indices],
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )
        
        ax.set_title('Attention Weights Across Modalities')
        ax.set_xlabel('Modality')
        ax.set_ylabel('Sample')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'attention_weights.png', dpi=300)
        plt.close()
        
        # Average attention per modality
        fig, ax = plt.subplots(figsize=(8, 6))
        avg_attention = attention_weights.mean(axis=0)
        
        ax.bar(modality_names, avg_attention)
        ax.set_ylabel('Average Attention Weight')
        ax.set_title('Average Attention per Modality')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'attention_average.png', dpi=300)
        plt.close()
        
        logger.info(f"Attention visualizations saved to {self.output_dir}")
    
    def generate_counterfactuals(
        self,
        model: Any,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None,
        num_samples: int = 5,
        num_counterfactuals: int = 3
    ) -> Optional[List[Any]]:
        """Generate counterfactual explanations using DiCE.
        
        Args:
            model: Trained model
            X_train: Training data
            X_test: Test data
            y_train: Training labels
            feature_names: Names of features
            num_samples: Number of test samples to explain
            num_counterfactuals: Number of counterfactuals per sample
        
        Returns:
            List of counterfactual explanations
        """
        if not DICE_AVAILABLE:
            logger.warning("DiCE not available")
            return None
        
        logger.info(f"Generating counterfactual explanations for {num_samples} samples")
        
        try:
            import pandas as pd
            
            # Prepare data
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
            
            df_train = pd.DataFrame(X_train, columns=feature_names)
            df_train['target'] = y_train
            
            # Create DiCE data object
            d = dice_ml.Data(
                dataframe=df_train,
                continuous_features=feature_names,
                outcome_name='target'
            )
            
            # Create DiCE model
            m = dice_ml.Model(model=model, backend='sklearn')
            
            # Create DiCE explainer
            exp = dice_ml.Dice(d, m, method='random')
            
            counterfactuals = []
            
            for i in range(min(num_samples, len(X_test))):
                query_instance = pd.DataFrame([X_test[i]], columns=feature_names)
                
                cf = exp.generate_counterfactuals(
                    query_instance,
                    total_CFs=num_counterfactuals,
                    desired_class="opposite"
                )
                
                counterfactuals.append(cf)
                
                # Visualize
                cf.visualize_as_dataframe(show_only_changes=True)
            
            logger.info(f"Counterfactual explanations generated")
            return counterfactuals
            
        except Exception as e:
            logger.error(f"Counterfactual generation failed: {e}")
            return None
    
    def _plot_feature_importance(
        self,
        importance: np.ndarray,
        feature_names: List[str],
        method_name: str,
        top_k: int = 20
    ):
        """Plot feature importance."""
        # Sort by importance
        indices = np.argsort(importance)[::-1][:top_k]
        
        fig, ax = plt.subplots(figsize=(10, max(6, top_k * 0.3)))
        
        ax.barh(range(len(indices)), importance[indices])
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_k} Feature Importance ({method_name})')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'feature_importance_{method_name.lower()}.png', dpi=300)
        plt.close()


__all__ = ["ExplainabilityAnalyzer"]
