#!/usr/bin/env python3
"""
Evaluation Script for ViT + Adapter Few-Shot Learning

Evaluates trained model on Mini-ImageNet test set with confidence intervals.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import create_vit_with_adapters
from data import FewShotDataModule
from utils import compute_accuracy, compute_confidence_interval, set_seed, load_checkpoint


def evaluate(
    model,
    dataloader,
    device,
    n_way: int,
    num_episodes: int
) -> dict:
    """
    Evaluate model on test episodes.
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    all_accuracies = []
    all_losses = []
    
    print(f"\nEvaluating on {num_episodes} episodes...")
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", total=num_episodes)
        
        for support_images, support_labels, query_images, query_labels in pbar:
            # Move to device
            support_images = support_images.to(device)
            support_labels = support_labels.to(device)
            query_images = query_images.to(device)
            query_labels = query_labels.to(device)
            
            # Forward pass
            logits, prototypes = model.forward_episode(
                support_images, support_labels, query_images, n_way
            )
            
            # Compute loss and accuracy
            loss = F.cross_entropy(logits, query_labels)
            acc = compute_accuracy(logits, query_labels)
            
            all_losses.append(loss.item())
            all_accuracies.append(acc)
            
            # Update progress bar
            current_mean = np.mean(all_accuracies)
            pbar.set_postfix({'mean_acc': f'{current_mean:.4f}'})
    
    # Compute statistics
    mean_acc, ci_95 = compute_confidence_interval(all_accuracies, confidence=0.95)
    mean_loss = np.mean(all_losses)
    
    results = {
        'mean_accuracy': mean_acc,
        'ci_95': ci_95,
        'mean_loss': mean_loss,
        'num_episodes': num_episodes,
        'all_accuracies': all_accuracies
    }
    
    return results


def main(config_path: str, checkpoint_path: str, num_episodes: int = None):
    """Main evaluation function."""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed for reproducibility
    set_seed(config.get('seed', 42))
    
    # Device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    print("Creating model...")
    model = create_vit_with_adapters(config)
    model = model.to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path, model)
    print(f"Loaded model from epoch {checkpoint['epoch']} with best acc: {checkpoint['best_acc']:.4f}")
    
    # Override number of episodes if specified
    n_episodes = num_episodes or config['few_shot']['num_episodes_test']
    
    # Create test dataloader
    print("Creating test dataloader...")
    data_module = FewShotDataModule(
        data_root=config['data']['data_root'],
        n_way=config['few_shot']['n_way'],
        k_shot=config['few_shot']['k_shot'],
        q_query=config['few_shot']['q_query'],
        num_episodes_test=n_episodes,
        image_size=config['model']['image_size'],
        num_workers=config['data']['num_workers'],
        augment=False
    )
    
    test_loader = data_module.test_dataloader()
    
    # Evaluate
    results = evaluate(
        model, test_loader, device,
        config['few_shot']['n_way'],
        n_episodes
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Dataset: Mini-ImageNet (test)")
    print(f"Setting: {config['few_shot']['n_way']}-way {config['few_shot']['k_shot']}-shot")
    print(f"Query samples per class: {config['few_shot']['q_query']}")
    print(f"Number of episodes: {results['num_episodes']}")
    print("-"*60)
    print(f"Accuracy: {results['mean_accuracy']*100:.2f}% ± {results['ci_95']*100:.2f}% (95% CI)")
    print(f"Mean Loss: {results['mean_loss']:.4f}")
    print("="*60)
    
    return results


def compare_shots(config_path: str, checkpoint_dir: str):
    """
    Compare performance across different shot settings.
    
    Looks for checkpoints with naming pattern: *_5way_1shot_*.pth, *_5way_5shot_*.pth
    """
    print("\n" + "="*60)
    print("COMPARING ACROSS SHOT SETTINGS")
    print("="*60)
    
    checkpoint_dir = Path(checkpoint_dir)
    
    # Find checkpoints for different shots
    for k_shot in [1, 5]:
        pattern = f"*_{k_shot}shot_*best.pth"
        checkpoints = list(checkpoint_dir.glob(pattern))
        
        if checkpoints:
            # Use the most recent one
            checkpoint_path = sorted(checkpoints)[-1]
            print(f"\n{k_shot}-shot checkpoint: {checkpoint_path.name}")
            
            # Temporarily modify config
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            config['few_shot']['k_shot'] = k_shot
            
            # Save temporary config
            temp_config = f"/tmp/temp_config_{k_shot}shot.yaml"
            with open(temp_config, 'w') as f:
                yaml.dump(config, f)
            
            # Evaluate
            results = main(temp_config, str(checkpoint_path), num_episodes=600)
            
            # Clean up
            os.remove(temp_config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ViT + Adapter for Few-Shot Learning")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=None,
        help="Number of test episodes (overrides config)"
    )
    parser.add_argument(
        "--compare_shots",
        action="store_true",
        help="Compare different shot settings"
    )
    
    args = parser.parse_args()
    
    if args.compare_shots:
        checkpoint_dir = str(Path(args.checkpoint).parent)
        compare_shots(args.config, checkpoint_dir)
    else:
        main(args.config, args.checkpoint, args.num_episodes)
