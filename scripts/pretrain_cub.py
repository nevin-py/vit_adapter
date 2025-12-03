#!/usr/bin/env python3
"""
Pretrain ViT from scratch on CUB-200 using standard classification.

This creates a "pretrained" backbone that we can then adapt with adapters.
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import timm
import yaml


def get_transforms(split: str, image_size: int = 224):
    """Get transforms for pretraining."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4),
            transforms.ToTensor(),
            normalize
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ])


def train_epoch(model, loader, optimizer, scaler, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({
            'loss': f'{total_loss/total:.4f}',
            'acc': f'{100*correct/total:.1f}%'
        })
    
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, device):
    """Validate model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        with autocast():
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        
        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Pretrain ViT on CUB-200")
    parser.add_argument("--data_root", type=str, default="./data/cub_200")
    parser.add_argument("--model", type=str, default="vit_small_patch16_224")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    train_transform = get_transforms("train", args.image_size)
    val_transform = get_transforms("val", args.image_size)
    
    train_dataset = ImageFolder(f"{args.data_root}/train", transform=train_transform)
    val_dataset = ImageFolder(f"{args.data_root}/val", transform=val_transform)
    
    num_classes = len(train_dataset.classes)
    print(f"Training classes: {num_classes}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    # Create model from scratch (no pretraining!)
    print(f"\nCreating {args.model} from RANDOM initialization...")
    model = timm.create_model(
        args.model,
        pretrained=False,  # Random init!
        num_classes=num_classes
    )
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()
    
    # Training
    best_acc = 0
    save_path = Path(args.save_dir)
    save_path.mkdir(exist_ok=True)
    
    print(f"\nStarting pretraining for {args.epochs} epochs...")
    print("=" * 60)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs} (LR: {scheduler.get_last_lr()[0]:.6f})")
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scaler, device)
        val_loss, val_acc = validate(model, val_loader, device)
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {100*train_acc:.1f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {100*val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'num_classes': num_classes,
                'model_name': args.model
            }
            torch.save(checkpoint, save_path / "cub_pretrained_best.pth")
            print(f"  → New best model saved! Acc: {100*val_acc:.1f}%")
    
    print("\n" + "=" * 60)
    print(f"Pretraining complete! Best validation accuracy: {100*best_acc:.1f}%")
    print(f"Model saved to: {save_path / 'cub_pretrained_best.pth'}")


if __name__ == "__main__":
    main()
