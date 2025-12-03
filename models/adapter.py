"""
Adapter Modules for Vision Transformer

Implements lightweight adapter layers that can be inserted into pre-trained
ViT models for parameter-efficient fine-tuning on few-shot learning tasks.

Reference: "Parameter-Efficient Transfer Learning for NLP" (Houlsby et al., 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Adapter(nn.Module):
    """
    Bottleneck adapter module.
    
    Architecture:
        Input (d) -> Down-projection (d -> r) -> Nonlinearity -> Up-projection (r -> d) -> Output
    
    where d is the input dimension and r is the bottleneck (hidden) dimension.
    A residual connection is added: output = x + scale * adapter(x)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        scale: float = 1.0,
        init_scale: float = 1e-3
    ):
        """
        Args:
            input_dim: Input feature dimension (ViT hidden size, e.g., 768)
            hidden_dim: Bottleneck dimension (much smaller, e.g., 64)
            dropout: Dropout probability
            scale: Scaling factor for adapter output
            init_scale: Scale for weight initialization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.scale = scale
        
        # Down-projection: d -> r
        self.down_proj = nn.Linear(input_dim, hidden_dim)
        
        # Non-linearity
        self.act = nn.GELU()
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Up-projection: r -> d
        self.up_proj = nn.Linear(hidden_dim, input_dim)
        
        # Initialize weights
        self._init_weights(init_scale)
    
    def _init_weights(self, init_scale: float):
        """Initialize adapter weights near zero for stable training start."""
        nn.init.normal_(self.down_proj.weight, std=init_scale)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.up_proj.weight, std=init_scale)
        nn.init.zeros_(self.up_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch, seq_len, input_dim)
        """
        # Adapter path
        residual = x
        x = self.down_proj(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        
        # Residual connection with scaling
        return residual + self.scale * x


class ParallelAdapter(nn.Module):
    """
    Parallel adapter module (alternative design).
    
    Instead of sequential adapter after attention/FFN, this runs in parallel
    and adds to the output. Can be more effective for some tasks.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        scale: float = 1.0
    ):
        super().__init__()
        
        self.adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )
        self.scale = scale
        
        # Initialize near zero
        self._init_weights()
    
    def _init_weights(self):
        for module in self.adapter:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=1e-3)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, parallel_input: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Main pathway output
            parallel_input: Input to adapter (typically same as attention input)
        """
        return x + self.scale * self.adapter(parallel_input)


class AdapterConfig:
    """Configuration for adapter modules."""
    
    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        scale: float = 1.0,
        position: str = "both",  # "after_attention", "after_ffn", or "both"
        adapter_type: str = "sequential"  # "sequential" or "parallel"
    ):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.scale = scale
        self.position = position
        self.adapter_type = adapter_type
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "AdapterConfig":
        return cls(**config_dict)


def count_adapter_parameters(model: nn.Module) -> tuple:
    """
    Count trainable vs total parameters.
    
    Returns:
        (trainable_params, total_params, percentage)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    percentage = 100 * trainable / total if total > 0 else 0
    
    return trainable, total, percentage


def freeze_model_except_adapters(model: nn.Module):
    """Freeze all parameters except adapter modules."""
    for name, param in model.named_parameters():
        if "adapter" not in name.lower():
            param.requires_grad = False
        else:
            param.requires_grad = True


def unfreeze_adapters(model: nn.Module):
    """Ensure adapter parameters are trainable."""
    for name, param in model.named_parameters():
        if "adapter" in name.lower():
            param.requires_grad = True
