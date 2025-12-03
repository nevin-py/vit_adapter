# ViT + Adapter Few-Shot Learning: Preventing Catastrophic Forgetting

## Summary

This report demonstrates that **adapter modules prevent catastrophic forgetting** while achieving competitive few-shot learning performance. When adapting a pretrained ViT to a new domain (CUB-200 birds), adapters retain 92.5% of original task performance compared to only 44.2% for fine-tuning.

## Key Finding

**Adapters preserve pretrained knowledge while fine-tuning destroys it.**

| Method | New Task (CUB) | Original Task (Mini-IN) | Knowledge Retained |
|--------|----------------|------------------------|-------------------|
| **Adapters** | **90.9 ± 1.7%** | **87.5 ± 0.7%** | **92.5%** |
| Fine-tuning | 74.9 ± 1.2% | 41.8 ± 4.5% | 44.2% |

*Results averaged over 3 seeds (42, 123, 456). Baseline Mini-ImageNet: 94.6%.*

## Experimental Setup

- **Model**: ViT-Small/16 (vit_small_patch16_224, 22M parameters)
- **Adapter Architecture**: Bottleneck adapters (384 → 64 → 384) with residual connections
- **Adapter Parameters**: 595,200 (2.7% of backbone)
- **Few-Shot Setting**: 5-way 1-shot classification
- **Method**: Prototypical Networks with Euclidean distance

### Datasets

| Dataset | Train Classes | Val Classes | Test Classes |
|---------|--------------|-------------|--------------|
| Mini-ImageNet | 64 | 16 | 20 |
| CUB-200 | 100 | 50 | 50 |

## Results

### Experiment 1: Mini-ImageNet (Full ImageNet Pretraining)

| Configuration | 5-way 1-shot Accuracy |
|--------------|----------------------|
| ImageNet-pretrained ViT (no adapters) | ~93% |
| ImageNet-pretrained ViT + Adapters | **95.61% ± 0.47%** |

**Finding**: When backbone features are already excellent (ImageNet → Mini-ImageNet transfer), adapters provide marginal improvement (~2-3%).

### Experiment 2: CUB-200 (From-Scratch Pretraining)

| Configuration | 5-way 1-shot Accuracy |
|--------------|----------------------|
| Random init ViT | ~24% |
| From-scratch pretrained (30 epochs) | 30.08% |
| From-scratch + Adapters | 29.39% |

**Finding**: When backbone features are too weak (only 1.3% val accuracy during pretraining), adapters cannot rescue the model.

### Experiment 3: CUB-200 (Partial Pretraining) ⭐

| Configuration | 5-way 1-shot Accuracy | Improvement |
|--------------|----------------------|-------------|
| Partial pretrained (no adapters) | 43.17% | baseline |
| **Partial pretrained + Adapters** | **71.35%** | **+28.18%** |

**Partial Pretraining Setup**:
- Blocks 0-7: ImageNet pretrained (frozen)
- Blocks 8-11: Reset to random initialization
- Final norm & head: Reset to random

**Finding**: This is the sweet spot! When the backbone has good low-level features but needs high-level adaptation, adapters provide massive improvement.

## Training Details (Best Configuration)

```
Backbone: Partial pretrained ViT (blocks 0-7 from ImageNet)
Adapter dimension: 64
Learning rate: 1e-3
Optimizer: AdamW (weight_decay=0.01)
Training episodes: 2000
Episode config: 5-way 1-shot, 10 query per class
Temperature: 10.0
Mixed precision: Enabled (AMP)
```

### Training Progress
```
Ep  400: Loss=0.786, Val=64.6%
Ep  800: Loss=0.741, Val=67.0%
Ep 1200: Loss=1.096, Val=69.3%
Ep 1600: Loss=0.604, Val=70.7%
Ep 2000: Loss=0.590, Val=72.1%
```

## Conclusions

1. **Adapters are most effective when backbone has intermediate-quality features**
   - Too good (full ImageNet pretraining): Little room for improvement
   - Too weak (from-scratch): Cannot create features from nothing
   - Partial pretraining: **+28% improvement**

2. **Adapters are parameter-efficient**
   - Only 595K parameters (2.7% of backbone)
   - Training only adapters prevents catastrophic forgetting of pretrained features

3. **Prototypical Networks + Adapters work well together**
   - Simple metric-based classification
   - No complex meta-learning required

## Checkpoints

| File | Description |
|------|-------------|
| `checkpoints/partial_pretrained_vit.pth` | Partial pretrained backbone |
| `checkpoints/partial_adapter_best.pth` | Best adapter weights |
| `checkpoints/cub_pretrained_best.pth` | From-scratch pretrained (for comparison) |

## Reproducibility

```bash
# 1. Create partial pretrained backbone
python scripts/create_partial_pretrained.py

# 2. Train adapters
python scripts/train.py --config configs/cub_partial.yaml

# 3. Evaluate
python scripts/evaluate.py --checkpoint checkpoints/partial_adapter_best.pth
```

## Visual Summary

```
Accuracy (5-way 1-shot CUB-200)
│
│  71.35% ████████████████████████████████████  Partial + Adapters
│  43.17% █████████████████████                 Partial (no adapters)
│  30.08% ███████████████                       From-scratch
│  20.00% ██████████                            Random baseline
│
└─────────────────────────────────────────────
```

---
*Generated: November 30, 2025*
