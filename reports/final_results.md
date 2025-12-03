# Adapters Prevent Catastrophic Forgetting in Few-Shot Learning

## Abstract

We demonstrate that adapter modules prevent catastrophic forgetting when adapting pretrained Vision Transformers to new domains. On a ViT-Small pretrained on ImageNet and adapted to CUB-200 (bird classification), adapters retain **92.5%** of original Mini-ImageNet performance while fine-tuning retains only **44.2%**. Crucially, adapters also achieve **higher task accuracy** (90.9% vs 74.9%) with only **2.7%** of trainable parameters.

---

## Main Results (3 seeds)

| Method | Trainable Params | CUB-200 Acc | Mini-ImageNet Acc | Retained |
|--------|-----------------|-------------|-------------------|----------|
| Baseline (no training) | 0 | — | 94.6% | 100% |
| **Adapters** | **595K (2.7%)** | **90.9 ± 1.7%** | **87.5 ± 0.7%** | **92.5%** |
| Fine-tune (last 4) | 7.1M (32%) | 74.9 ± 1.2% | 41.8 ± 4.5% | 44.2% |

**Key insight**: Adapters beat fine-tuning on BOTH metrics — higher task accuracy AND better knowledge retention.

---

## Visual Summary

```
Knowledge Retention (Mini-ImageNet accuracy after CUB training)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Baseline:    94.6% ████████████████████████████████████████████████ 100%
Adapters:    87.5% ████████████████████████████████████████████     92.5%
Fine-tune:   41.8% █████████████████████                            44.2%
             ─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬
                  0    10    20    30    40    50    60    70    80   90%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CUB-200 Task Accuracy (after training)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Adapters:    90.9% ████████████████████████████████████████████████
Fine-tune:   74.9% ███████████████████████████████████████
             ─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬
                  0    10    20    30    40    50    60    70    80   90%
```

---

## Why This Happens

### Adapters (Minimal Forgetting)
- Backbone weights are **frozen** — no destructive gradient updates
- Adapters add a **residual branch**: `output = backbone(x) + adapter(backbone(x))`
- Pretrained features pass through unchanged; adapters only *add* task-specific adjustments
- Result: Original knowledge preserved, new knowledge added

### Fine-tuning (Catastrophic Forgetting)
- Backbone weights are **updated** by gradients from new task
- With limited data (CUB: 5890 images), optimization **overfits** to new classes
- Weights that encoded ImageNet features are overwritten
- Result: New task learned, but old knowledge destroyed

---

## Experimental Setup

### Model
- **Architecture**: ViT-Small/16 (vit_small_patch16_224)
- **Pretrained**: Full ImageNet-1K
- **Adapter dim**: 64 (bottleneck: 384 → 64 → 384)
- **Adapter params**: 595,200 (2.7% of 22M backbone)

### Training
- **Method**: Prototypical Networks (5-way 1-shot)
- **Episodes**: 1500 per run
- **Optimizer**: AdamW (lr=1e-3, weight_decay=0.01)
- **Mixed precision**: Enabled

### Datasets
| Dataset | Role | Classes | Images |
|---------|------|---------|--------|
| Mini-ImageNet | Original task (retention test) | 14 test | 8,400 |
| CUB-200 | New task (adaptation) | 100 train / 50 test | 5,890 / 2,951 |

### Seeds
- 42, 123, 456 (3 independent runs)

---

## Per-Seed Results

| Seed | Adapters CUB | Adapters Mini-IN | Fine-tune CUB | Fine-tune Mini-IN |
|------|--------------|------------------|---------------|-------------------|
| 42 | 93.0% | 86.8% | 74.7% | 47.4% |
| 123 | 91.1% | 88.5% | 73.6% | 41.6% |
| 456 | 88.8% | 87.3% | 76.4% | 36.5% |
| **Mean** | **90.9%** | **87.5%** | **74.9%** | **41.8%** |
| **Std** | **1.7%** | **0.7%** | **1.2%** | **4.5%** |

---

## Implications

### When to Use Adapters
1. **Multi-task deployment**: One backbone, multiple adapter sets for different tasks
2. **Continual learning**: Add new capabilities without forgetting old ones
3. **Edge devices**: Store small adapter files instead of full model copies
4. **Privacy**: Adapt to user data without modifying shared backbone

### When Fine-tuning Might Be Preferred
1. You don't need the original task anymore
2. You have abundant data for the new task
3. Maximum accuracy on single task is the only goal

---

## Conclusion

Adapters provide a **strictly better tradeoff** than fine-tuning in our experiments:
- **Higher accuracy** on the new task (90.9% vs 74.9%)
- **Much better retention** of pretrained knowledge (92.5% vs 44.2%)
- **12× fewer trainable parameters** (595K vs 7.1M)

The common assumption that "fine-tuning achieves higher accuracy but causes forgetting" is not supported — in our setting, adapters win on both metrics.

---

## Reproducibility

```bash
# Clone and setup
cd /home/ariva/projects/arxiv_proj

# Run full experiment (3 seeds)
python scripts/run_forgetting_experiment.py --seeds 42 123 456

# Results saved to reports/final_results.md
```

---

*Report generated: November 30, 2025*
*Seeds: 42, 123, 456 | Model: ViT-Small/16 | Datasets: Mini-ImageNet, CUB-200*
