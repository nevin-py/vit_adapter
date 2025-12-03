#!/usr/bin/env python3
"""
Training Script for ViT + Adapter Few-Shot Learning

Trains adapter modules on Mini-ImageNet using prototypical networks.
Supports mixed precision training for RTX 3050 and similar GPUs.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import create_vit_with_adapters, count_adapter_parameters
from data import FewShotDataModule
from utils import (
    compute_accuracy,
    AverageMeter,
    EarlyStopping,
    set_seed,
    get_optimizer,
    get_scheduler,
    save_checkpoint,
    load_checkpoint
)


def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """Set up logging to file and console."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{experiment_name}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def train_epoch(
    model,
    dataloader,
    optimizer,
    device,
    n_way: int,
    logger: logging.Logger,
    scaler: GradScaler = None,
    use_amp: bool = True
) -> tuple:
    """
    Train for one epoch.
    
    Returns:
        (average_loss, average_accuracy)
    """
    model.train()
    
    loss_meter = AverageMeter("Loss")
    acc_meter = AverageMeter("Accuracy")
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    
    for support_images, support_labels, query_images, query_labels in pbar:
        # Move to device
        support_images = support_images.to(device)
        support_labels = support_labels.to(device)
        query_images = query_images.to(device)
        query_labels = query_labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        with autocast(enabled=use_amp):
            logits, _ = model.forward_episode(
                support_images, support_labels, query_images, n_way
            )
            loss = F.cross_entropy(logits, query_labels)
        
        # Backward pass with gradient scaling
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Compute accuracy
        acc = compute_accuracy(logits, query_labels)
        
        # Update meters
        loss_meter.update(loss.item())
        acc_meter.update(acc)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.4f}'
        })
    
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate(
    model,
    dataloader,
    device,
    n_way: int,
    logger: logging.Logger,
    use_amp: bool = True
) -> tuple:
    """
    Validate model on validation set.
    
    Returns:
        (average_loss, average_accuracy, list_of_accuracies)
    """
    model.eval()
    
    loss_meter = AverageMeter("Loss")
    acc_meter = AverageMeter("Accuracy")
    accuracies = []
    
    pbar = tqdm(dataloader, desc="Validation", leave=False)
    
    for support_images, support_labels, query_images, query_labels in pbar:
        # Move to device
        support_images = support_images.to(device)
        support_labels = support_labels.to(device)
        query_images = query_images.to(device)
        query_labels = query_labels.to(device)
        
        # Forward pass with mixed precision
        with autocast(enabled=use_amp):
            logits, _ = model.forward_episode(
                support_images, support_labels, query_images, n_way
            )
            loss = F.cross_entropy(logits, query_labels)
        
        # Compute accuracy
        acc = compute_accuracy(logits, query_labels)
        
        # Update meters
        loss_meter.update(loss.item())
        acc_meter.update(acc)
        accuracies.append(acc)
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.4f}'
        })
    
    return loss_meter.avg, acc_meter.avg, accuracies


def main(config_path: str, resume: str = None):
    """Main training function."""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set up experiment
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_way = config['few_shot']['n_way']
    k_shot = config['few_shot']['k_shot']
    experiment_name = f"vit_adapter_{n_way}way_{k_shot}shot_{timestamp}"
    
    # Set up logging
    logger = setup_logging(config['logging']['log_dir'], experiment_name)
    logger.info(f"Starting experiment: {experiment_name}")
    logger.info(f"Configuration: {config}")
    
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model
    logger.info("Creating model...")
    model = create_vit_with_adapters(config)
    model = model.to(device)
    
    # Print parameter counts
    trainable, total, pct = count_adapter_parameters(model)
    logger.info(f"Total parameters: {total:,}")
    logger.info(f"Trainable parameters: {trainable:,} ({pct:.2f}%)")
    
    # Create data module
    logger.info("Creating data loaders...")
    data_module = FewShotDataModule(
        data_root=config['data']['data_root'],
        n_way=config['few_shot']['n_way'],
        k_shot=config['few_shot']['k_shot'],
        q_query=config['few_shot']['q_query'],
        num_episodes_train=config['few_shot']['num_episodes_train'],
        num_episodes_val=config['few_shot']['num_episodes_val'],
        image_size=config['model']['image_size'],
        num_workers=config['data']['num_workers'],
        augment=config['data']['augmentation'].get('random_crop', True)
    )
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    
    # Create optimizer and scheduler
    optimizer = get_optimizer(model, config['training'])
    scheduler = get_scheduler(optimizer, config['training'], config['training']['epochs'])
    
    # Mixed precision training
    use_amp = config.get('use_amp', True) and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None
    logger.info(f"Mixed precision training: {'enabled' if use_amp else 'disabled'}")
    
    # Early stopping
    early_stopping = EarlyStopping(patience=15, mode='max')
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_acc = 0.0
    
    if resume:
        logger.info(f"Resuming from checkpoint: {resume}")
        checkpoint = load_checkpoint(resume, model, optimizer, scheduler)
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
    
    # Create checkpoint directory
    save_dir = Path(config['logging']['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    logger.info("Starting training...")
    
    for epoch in range(start_epoch, config['training']['epochs']):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{config['training']['epochs']}")
        logger.info(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, device,
            config['few_shot']['n_way'], logger, scaler, use_amp
        )
        logger.info(f"Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        
        # Validate
        val_loss, val_acc, val_accuracies = validate(
            model, val_loader, device,
            config['few_shot']['n_way'], logger, use_amp
        )
        logger.info(f"Val - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
        
        # Update scheduler
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = save_dir / f"{experiment_name}_best.pth"
            save_checkpoint(model, optimizer, epoch, best_acc, str(save_path), scheduler)
            logger.info(f"New best model saved! Accuracy: {best_acc:.4f}")
        
        # Save periodic checkpoint
        if (epoch + 1) % config['logging']['save_interval'] == 0:
            save_path = save_dir / f"{experiment_name}_epoch{epoch+1}.pth"
            save_checkpoint(model, optimizer, epoch, best_acc, str(save_path), scheduler)
        
        # Early stopping check
        if early_stopping(val_acc):
            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            break
    
    logger.info(f"\nTraining completed! Best validation accuracy: {best_acc:.4f}")
    
    # Save final model
    save_path = save_dir / f"{experiment_name}_final.pth"
    save_checkpoint(model, optimizer, epoch, best_acc, str(save_path), scheduler)
    logger.info(f"Final model saved to {save_path}")
    
    return best_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ViT + Adapter for Few-Shot Learning")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    main(args.config, args.resume)
