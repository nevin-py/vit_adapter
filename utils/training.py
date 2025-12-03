"""
Few-Shot Learning Utilities

Training utilities, metrics, and helper functions for few-shot learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute classification accuracy.
    
    Args:
        logits: (N, num_classes) prediction logits
        labels: (N,) ground truth labels
        
    Returns:
        Accuracy as float
    """
    predictions = logits.argmax(dim=-1)
    correct = (predictions == labels).float().sum()
    return (correct / len(labels)).item()


def compute_confidence_interval(accuracies: list, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Compute mean and confidence interval for accuracy.
    
    Args:
        accuracies: List of episode accuracies
        confidence: Confidence level (default 0.95 for 95% CI)
        
    Returns:
        (mean, confidence_interval)
    """
    accuracies = np.array(accuracies)
    n = len(accuracies)
    mean = np.mean(accuracies)
    std = np.std(accuracies)
    
    # t-value for 95% confidence with n-1 degrees of freedom
    from scipy import stats
    t_value = stats.t.ppf((1 + confidence) / 2, n - 1)
    ci = t_value * std / np.sqrt(n)
    
    return mean, ci


class PrototypicalLoss(nn.Module):
    """
    Prototypical Networks loss function.
    
    Computes cross-entropy loss using negative distances as logits.
    """
    
    def __init__(self, distance_metric: str = "euclidean"):
        super().__init__()
        self.distance_metric = distance_metric
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute prototypical loss.
        
        Args:
            logits: (n_query, n_way) negative distances
            labels: (n_query,) ground truth labels
            
        Returns:
            Cross-entropy loss
        """
        return F.cross_entropy(logits, labels)


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "max"):
        """
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: "max" for accuracy, "min" for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        Check if should stop.
        
        Args:
            score: Current validation score
            
        Returns:
            True if should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    Create optimizer for model.
    
    Args:
        model: Model to optimize
        config: Training configuration
        
    Returns:
        Optimizer
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer_name = config.get('optimizer', 'adamw').lower()
    lr = config.get('learning_rate', 0.001)
    weight_decay = config.get('weight_decay', 0.0001)
    
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            trainable_params, lr=lr, weight_decay=weight_decay,
            momentum=config.get('momentum', 0.9)
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def get_scheduler(optimizer: torch.optim.Optimizer, config: dict, num_epochs: int):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        config: Training configuration
        num_epochs: Total number of epochs
        
    Returns:
        LR scheduler
    """
    scheduler_name = config.get('scheduler', 'cosine').lower()
    warmup_epochs = config.get('warmup_epochs', 0)
    
    if scheduler_name == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs - warmup_epochs
        )
    elif scheduler_name == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.get('step_size', 30), gamma=0.1
        )
    elif scheduler_name == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
    elif scheduler_name == 'none':
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    return scheduler


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    path: str,
    scheduler=None
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None
) -> Dict:
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint
