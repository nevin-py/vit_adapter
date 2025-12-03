"""
Vision Transformer with Adapter Modules for Few-Shot Learning

This module implements a ViT backbone with injectable adapter modules
for parameter-efficient fine-tuning on few-shot classification tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
import timm
from functools import partial

from .adapter import Adapter, AdapterConfig, freeze_model_except_adapters, count_adapter_parameters


class AdaptedAttention(nn.Module):
    """
    Wrapper around ViT attention with optional adapter after attention.
    """
    
    def __init__(self, original_attn: nn.Module, adapter_config: Optional[AdapterConfig] = None):
        super().__init__()
        self.attn = original_attn
        
        # Add adapter after attention if configured
        if adapter_config and adapter_config.position in ["after_attention", "both"]:
            # Get hidden dimension from attention module
            if hasattr(original_attn, 'qkv'):
                hidden_dim = original_attn.qkv.in_features
            else:
                hidden_dim = 768  # Default ViT-Base
            
            self.adapter = Adapter(
                input_dim=hidden_dim,
                hidden_dim=adapter_config.hidden_dim,
                dropout=adapter_config.dropout,
                scale=adapter_config.scale
            )
        else:
            self.adapter = None
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # Pass through any additional arguments (like attn_mask) to the original attention
        x = self.attn(x, **kwargs)
        if self.adapter is not None:
            x = self.adapter(x)
        return x


class AdaptedMLP(nn.Module):
    """
    Wrapper around ViT MLP/FFN with optional adapter after FFN.
    """
    
    def __init__(self, original_mlp: nn.Module, adapter_config: Optional[AdapterConfig] = None):
        super().__init__()
        self.mlp = original_mlp
        
        # Add adapter after FFN if configured
        if adapter_config and adapter_config.position in ["after_ffn", "both"]:
            # Get hidden dimension from MLP
            if hasattr(original_mlp, 'fc1'):
                hidden_dim = original_mlp.fc1.in_features
            else:
                hidden_dim = 768  # Default ViT-Base
            
            self.adapter = Adapter(
                input_dim=hidden_dim,
                hidden_dim=adapter_config.hidden_dim,
                dropout=adapter_config.dropout,
                scale=adapter_config.scale
            )
        else:
            self.adapter = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        if self.adapter is not None:
            x = self.adapter(x)
        return x


class ViTWithAdapters(nn.Module):
    """
    Vision Transformer with Adapter modules for few-shot learning.
    
    Uses a pre-trained ViT backbone with lightweight adapter modules
    inserted for parameter-efficient fine-tuning.
    """
    
    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        num_classes: int = 64,
        adapter_config: Optional[AdapterConfig] = None,
        freeze_backbone: bool = True
    ):
        """
        Args:
            model_name: timm model name for ViT
            pretrained: Whether to load pretrained weights
            num_classes: Number of output classes (for classification head)
            adapter_config: Configuration for adapter modules
            freeze_backbone: Whether to freeze the ViT backbone
        """
        super().__init__()
        
        self.model_name = model_name
        self.adapter_config = adapter_config
        
        # Load pre-trained ViT from timm
        self.vit = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Get feature dimension
        self.feature_dim = self.vit.embed_dim
        
        # Insert adapters into transformer blocks
        if adapter_config is not None:
            self._insert_adapters()
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        # Classification head (can be replaced for few-shot learning)
        self.head = nn.Linear(self.feature_dim, num_classes)
        
        # Print parameter statistics
        trainable, total, pct = count_adapter_parameters(self)
        print(f"Model: {model_name}")
        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,} ({pct:.2f}%)")
    
    def _insert_adapters(self):
        """Insert adapter modules into ViT blocks."""
        for block in self.vit.blocks:
            # Wrap attention with adapter
            if self.adapter_config.position in ["after_attention", "both"]:
                original_attn = block.attn
                block.attn = AdaptedAttention(original_attn, self.adapter_config)
            
            # Wrap MLP with adapter
            if self.adapter_config.position in ["after_ffn", "both"]:
                original_mlp = block.mlp
                block.mlp = AdaptedMLP(original_mlp, self.adapter_config)
    
    def _freeze_backbone(self):
        """Freeze all ViT backbone parameters, keep adapters trainable."""
        # Freeze everything first
        for param in self.vit.parameters():
            param.requires_grad = False
        
        # Unfreeze adapters
        for name, param in self.vit.named_parameters():
            if "adapter" in name.lower():
                param.requires_grad = True
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input images.
        
        Args:
            x: Input images of shape (batch, 3, H, W)
            
        Returns:
            Feature tensor of shape (batch, feature_dim)
        """
        return self.vit(x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for classification.
        
        Args:
            x: Input images of shape (batch, 3, H, W)
            
        Returns:
            Logits of shape (batch, num_classes)
        """
        features = self.extract_features(x)
        return self.head(features)
    
    def get_adapter_parameters(self) -> List[nn.Parameter]:
        """Get only adapter parameters for optimization."""
        adapter_params = []
        for name, param in self.named_parameters():
            if "adapter" in name.lower():
                adapter_params.append(param)
        return adapter_params
    
    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get all trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]


class PrototypicalViT(ViTWithAdapters):
    """
    ViT with adapters using Prototypical Networks for few-shot learning.
    
    Computes class prototypes from support set and classifies query samples
    based on distance to prototypes.
    """
    
    def __init__(self, *args, distance_metric: str = "euclidean", temperature: float = 1.0, **kwargs):
        """
        Args:
            distance_metric: "euclidean" or "cosine"
            temperature: Temperature scaling for logits (higher = softer probabilities)
        """
        # Don't create classification head for prototypical networks
        kwargs['num_classes'] = 1  # Placeholder
        super().__init__(*args, **kwargs)
        
        # Remove classification head (not needed for prototypical networks)
        self.head = nn.Identity()
        self.distance_metric = distance_metric
        self.temperature = temperature
    
    def compute_prototypes(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        n_way: int
    ) -> torch.Tensor:
        """
        Compute class prototypes from support set.
        
        Args:
            support_features: (n_way * k_shot, feature_dim)
            support_labels: (n_way * k_shot,)
            n_way: Number of classes
            
        Returns:
            Prototypes of shape (n_way, feature_dim)
        """
        prototypes = []
        for c in range(n_way):
            class_mask = support_labels == c
            class_features = support_features[class_mask]
            prototype = class_features.mean(dim=0)
            prototypes.append(prototype)
        
        return torch.stack(prototypes)  # (n_way, feature_dim)
    
    def compute_distances(
        self,
        query_features: torch.Tensor,
        prototypes: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute distances from queries to prototypes.
        
        Args:
            query_features: (n_query, feature_dim)
            prototypes: (n_way, feature_dim)
            
        Returns:
            Distances of shape (n_query, n_way)
        """
        if self.distance_metric == "euclidean":
            # Euclidean distance (not squared - more stable for softmax)
            distances = torch.cdist(query_features, prototypes, p=2)
        
        elif self.distance_metric == "cosine":
            # Cosine similarity (convert to distance)
            query_norm = F.normalize(query_features, dim=-1)
            proto_norm = F.normalize(prototypes, dim=-1)
            similarities = torch.mm(query_norm, proto_norm.t())
            distances = 1 - similarities  # Convert similarity to distance
        
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
        
        return distances
    
    def forward_episode(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        query_images: torch.Tensor,
        n_way: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a few-shot episode.
        
        Args:
            support_images: (n_way * k_shot, 3, H, W)
            support_labels: (n_way * k_shot,)
            query_images: (n_way * q_query, 3, H, W)
            n_way: Number of classes in episode
            
        Returns:
            logits: (n_query, n_way) - negative distances as logits
            prototypes: (n_way, feature_dim)
        """
        # Extract features
        support_features = self.extract_features(support_images)
        query_features = self.extract_features(query_images)
        
        # Compute prototypes
        prototypes = self.compute_prototypes(support_features, support_labels, n_way)
        
        # Compute distances (negative for logits - closer = higher)
        distances = self.compute_distances(query_features, prototypes)
        logits = -distances / self.temperature  # Temperature-scaled negative distance
        
        return logits, prototypes


def create_vit_with_adapters(config: dict) -> ViTWithAdapters:
    """
    Factory function to create ViT with adapters from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        ViTWithAdapters model
    """
    # Create adapter config
    adapter_cfg = None
    if config.get('adapter', {}).get('enabled', True):
        adapter_cfg = AdapterConfig(
            hidden_dim=config['adapter'].get('hidden_dim', 64),
            dropout=config['adapter'].get('dropout', 0.1),
            scale=config['adapter'].get('scale', 1.0),
            position=config['adapter'].get('position', 'both')
        )
    
    # Determine model class
    model_cls = PrototypicalViT  # Use prototypical networks for few-shot
    
    # Create model
    model = model_cls(
        model_name=config['model'].get('name', 'vit_base_patch16_224'),
        pretrained=config['model'].get('pretrained', True),
        num_classes=config['model'].get('num_classes', 64),
        adapter_config=adapter_cfg,
        freeze_backbone=config['training'].get('freeze_backbone', True),
        distance_metric=config.get('few_shot', {}).get('distance_metric', 'euclidean'),
        temperature=config.get('few_shot', {}).get('temperature', 10.0)
    )
    
    return model
