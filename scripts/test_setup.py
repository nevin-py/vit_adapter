#!/usr/bin/env python3
"""
Quick test script to verify the model and data pipeline work correctly.
Run this before full training to catch any issues early.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import yaml


def test_adapter_module():
    """Test the adapter module."""
    print("Testing Adapter Module...")
    
    from models.adapter import Adapter, count_adapter_parameters
    
    # Create adapter
    adapter = Adapter(input_dim=768, hidden_dim=64)
    
    # Test forward pass
    x = torch.randn(2, 197, 768)  # (batch, seq_len, dim)
    out = adapter(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    
    # Count parameters
    trainable, total, pct = count_adapter_parameters(adapter)
    print(f"  Adapter params: {total:,} (all trainable)")
    print("  ✓ Adapter module test passed!")


def test_vit_with_adapters():
    """Test ViT with adapters."""
    print("\nTesting ViT with Adapters...")
    
    from models.adapter import AdapterConfig
    from models.vit_adapter import PrototypicalViT, count_adapter_parameters
    
    # Create model
    adapter_config = AdapterConfig(hidden_dim=64, position="both")
    
    model = PrototypicalViT(
        model_name="vit_base_patch16_224",
        pretrained=True,
        adapter_config=adapter_config,
        freeze_backbone=True
    )
    
    # Test feature extraction
    x = torch.randn(4, 3, 224, 224)
    features = model.extract_features(x)
    
    assert features.shape == (4, 768), f"Feature shape: {features.shape}"
    
    # Test episode forward
    support = torch.randn(5, 3, 224, 224)  # 5-way 1-shot
    support_labels = torch.arange(5)
    query = torch.randn(15, 3, 224, 224)  # 15 queries
    
    logits, prototypes = model.forward_episode(support, support_labels, query, n_way=5)
    
    assert logits.shape == (15, 5), f"Logits shape: {logits.shape}"
    assert prototypes.shape == (5, 768), f"Prototypes shape: {prototypes.shape}"
    
    # Count parameters
    trainable, total, pct = count_adapter_parameters(model)
    print(f"  Total params: {total:,}")
    print(f"  Trainable params: {trainable:,} ({pct:.2f}%)")
    print("  ✓ ViT with Adapters test passed!")


def test_data_transforms():
    """Test data transforms."""
    print("\nTesting Data Transforms...")
    
    from data.mini_imagenet import get_transforms
    from PIL import Image
    import numpy as np
    
    # Create dummy image
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    
    # Test train transforms
    train_transform = get_transforms("train", image_size=224, augment=True)
    train_out = train_transform(img)
    assert train_out.shape == (3, 224, 224), f"Train shape: {train_out.shape}"
    
    # Test val transforms
    val_transform = get_transforms("val", image_size=224, augment=False)
    val_out = val_transform(img)
    assert val_out.shape == (3, 224, 224), f"Val shape: {val_out.shape}"
    
    print("  ✓ Data transforms test passed!")


def test_episode_collation():
    """Test episode collation function."""
    print("\nTesting Episode Collation...")
    
    from data.mini_imagenet import collate_episode
    import torch
    
    n_way, k_shot, q_query = 5, 1, 3
    
    # Create fake batch (n_way * (k_shot + q_query) samples)
    n_samples = n_way * (k_shot + q_query)
    batch = []
    
    # First k_shot samples for each class (support), then q_query for each class (query)
    labels = []
    for c in range(n_way):
        labels.extend([c] * k_shot)
    for c in range(n_way):
        labels.extend([c] * q_query)
    
    for i, label in enumerate(labels):
        img = torch.randn(3, 224, 224)
        batch.append((img, label))
    
    support_images, support_labels, query_images, query_labels = collate_episode(
        batch, n_way, k_shot, q_query
    )
    
    assert support_images.shape == (n_way * k_shot, 3, 224, 224)
    assert support_labels.shape == (n_way * k_shot,)
    assert query_images.shape == (n_way * q_query, 3, 224, 224)
    assert query_labels.shape == (n_way * q_query,)
    
    # Check label remapping
    assert support_labels.max() == n_way - 1
    assert query_labels.max() == n_way - 1
    
    print("  ✓ Episode collation test passed!")


def test_training_utils():
    """Test training utilities."""
    print("\nTesting Training Utilities...")
    
    from utils.training import (
        compute_accuracy, AverageMeter, EarlyStopping,
        get_optimizer, set_seed
    )
    
    # Test accuracy computation
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]])
    labels = torch.tensor([0, 1, 2])
    acc = compute_accuracy(logits, labels)
    assert acc == 1.0, f"Expected 100% accuracy, got {acc}"
    
    # Test average meter
    meter = AverageMeter("test")
    meter.update(1.0)
    meter.update(2.0)
    meter.update(3.0)
    assert meter.avg == 2.0
    
    # Test early stopping
    es = EarlyStopping(patience=3, mode="max")
    assert not es(0.5)   # Best = 0.5, counter = 0
    assert not es(0.6)   # Best = 0.6, counter = 0 (improved)
    assert not es(0.55)  # No improvement, counter = 1
    assert not es(0.54)  # No improvement, counter = 2
    assert es(0.53)      # No improvement, counter = 3 >= patience, triggers
    
    print("  ✓ Training utilities test passed!")


def test_full_pipeline():
    """Test the full training pipeline with a tiny dummy run."""
    print("\nTesting Full Pipeline (dummy)...")
    
    import torch.nn.functional as F
    from models.adapter import AdapterConfig
    from models.vit_adapter import PrototypicalViT
    from utils.training import compute_accuracy, get_optimizer
    
    # Create small model
    adapter_config = AdapterConfig(hidden_dim=16, position="both")
    model = PrototypicalViT(
        model_name="vit_base_patch16_224",
        pretrained=True,
        adapter_config=adapter_config,
        freeze_backbone=True
    )
    
    # Create optimizer
    config = {'optimizer': 'adamw', 'learning_rate': 0.001, 'weight_decay': 0.0001}
    optimizer = get_optimizer(model, config)
    
    # Simulate one training step
    n_way, k_shot, q_query = 3, 1, 2
    
    support = torch.randn(n_way * k_shot, 3, 224, 224)
    support_labels = torch.arange(n_way).repeat_interleave(k_shot)
    query = torch.randn(n_way * q_query, 3, 224, 224)
    query_labels = torch.arange(n_way).repeat_interleave(q_query)
    
    # Forward
    logits, _ = model.forward_episode(support, support_labels, query, n_way)
    loss = F.cross_entropy(logits, query_labels)
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Accuracy: {compute_accuracy(logits, query_labels):.4f}")
    print("  ✓ Full pipeline test passed!")


def main():
    print("="*60)
    print("ViT + Adapter Few-Shot Learning - Test Suite")
    print("="*60)
    
    try:
        test_adapter_module()
        test_vit_with_adapters()
        test_data_transforms()
        test_episode_collation()
        test_training_utils()
        test_full_pipeline()
        
        print("\n" + "="*60)
        print("All tests passed! ✓")
        print("="*60)
        print("\nYou can now run training with:")
        print("  python scripts/train.py --config configs/default.yaml")
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
