# Vision Transformer with Adapter Modules for Few-Shot Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)

A parameter-efficient approach to few-shot image classification by combining pre-trained Vision Transformers (ViT) with lightweight adapter modules.

## 🎯 Key Features

- **Pre-trained ViT Backbone**: Leverage powerful ImageNet-pretrained Vision Transformers
- **Parameter-Efficient Adapters**: Only ~0.5% of parameters are trainable
- **Prototypical Networks**: State-of-the-art few-shot learning algorithm
- **RTX 3050 Compatible**: Optimized for consumer GPUs with ~4GB VRAM

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Vision Transformer                        │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Patch     │    │  Position   │    │   Class     │     │
│  │  Embedding  │ +  │  Embedding  │ +  │   Token     │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                           ↓                                  │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Transformer Block × 12                  │   │
│  │  ┌───────────────────────────────────────────────┐  │   │
│  │  │ Multi-Head Self-Attention (FROZEN)            │  │   │
│  │  └───────────────────────────────────────────────┘  │   │
│  │                       ↓                              │   │
│  │  ┌───────────────────────────────────────────────┐  │   │
│  │  │ ★ Adapter Module (TRAINABLE)                  │  │   │
│  │  │   Down-proj → GELU → Up-proj + Residual       │  │   │
│  │  └───────────────────────────────────────────────┘  │   │
│  │                       ↓                              │   │
│  │  ┌───────────────────────────────────────────────┐  │   │
│  │  │ Feed-Forward Network (FROZEN)                 │  │   │
│  │  └───────────────────────────────────────────────┘  │   │
│  │                       ↓                              │   │
│  │  ┌───────────────────────────────────────────────┐  │   │
│  │  │ ★ Adapter Module (TRAINABLE)                  │  │   │
│  │  └───────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────┘   │
│                           ↓                                  │
│              Feature Extraction (768-dim)                    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                 Prototypical Networks                        │
│  Support Set → Prototypes → Query Classification             │
└─────────────────────────────────────────────────────────────┘
```

## 📊 Parameter Efficiency

| Component | Parameters | Trainable |
|-----------|------------|-----------|
| ViT-Base Backbone | ~86M | ❌ Frozen |
| Adapter Modules | ~400K | ✅ Yes |
| **Total Trainable** | **~0.5%** | |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vit-adapter-fewshot.git
cd vit-adapter-fewshot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

Download Mini-ImageNet from one of these sources:
- [Google Drive (Ren et al.)](https://drive.google.com/file/d/1fJAK5WZTjerW7EWHHQAR9pRJVNg1T1Y7/view)
- [Kaggle](https://www.kaggle.com/datasets/arjunashok33/miniimagenet)

```bash
# Prepare dataset
python scripts/download_data.py --data_root ./data/mini_imagenet

# Verify dataset
python scripts/download_data.py --verify --data_root ./data/mini_imagenet
```

### Training

```bash
# Train 5-way 1-shot
python scripts/train.py --config configs/default.yaml

# Train 5-way 5-shot
# Edit configs/default.yaml: k_shot: 5
python scripts/train.py --config configs/default.yaml
```

### Evaluation

```bash
# Evaluate on test set
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pth
```

## ⚙️ Configuration

Edit `configs/default.yaml` to customize:

```yaml
# Few-shot settings
few_shot:
  n_way: 5          # Classes per episode
  k_shot: 1         # Support samples per class (1-shot or 5-shot)
  q_query: 15       # Query samples per class

# Adapter settings
adapter:
  hidden_dim: 64    # Bottleneck dimension
  dropout: 0.1
  position: "both"  # "after_attention", "after_ffn", or "both"

# Training
training:
  epochs: 100
  learning_rate: 0.001
  freeze_backbone: true
```

## 📈 Expected Results

| Setting | Mini-ImageNet |
|---------|--------------|
| 5-way 1-shot | ~60-65% |
| 5-way 5-shot | ~75-80% |

*Results may vary based on random seed and hyperparameters.*

## 🔬 Method Details

### Adapter Module

The adapter follows a bottleneck architecture:
1. **Down-projection**: `d → r` (768 → 64)
2. **Non-linearity**: GELU activation
3. **Up-projection**: `r → d` (64 → 768)
4. **Residual**: `output = x + scale × adapter(x)`

Key benefits:
- Tiny parameter footprint (~0.5% of ViT)
- Preserves pre-trained knowledge
- Fast adaptation to new tasks

### Prototypical Networks

For few-shot classification:
1. Compute class prototypes from support set (mean of embeddings)
2. Classify queries by nearest prototype (Euclidean distance)
3. Train with cross-entropy loss on query predictions

## 📁 Project Structure

```
arxiv_proj/
├── configs/
│   └── default.yaml         # Configuration file
├── data/
│   ├── __init__.py
│   └── mini_imagenet.py     # Dataset and dataloaders
├── models/
│   ├── __init__.py
│   ├── adapter.py           # Adapter modules
│   └── vit_adapter.py       # ViT with adapters
├── scripts/
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation script
│   └── download_data.py     # Dataset preparation
├── utils/
│   ├── __init__.py
│   └── training.py          # Training utilities
├── requirements.txt
└── README.md
```

## 🔧 Advanced Usage

### Custom Adapter Configuration

```python
from models import AdapterConfig, ViTWithAdapters

config = AdapterConfig(
    hidden_dim=128,      # Larger bottleneck
    dropout=0.2,
    scale=0.5,           # Smaller residual scale
    position="both"
)

model = ViTWithAdapters(
    model_name="vit_base_patch16_224",
    pretrained=True,
    adapter_config=config,
    freeze_backbone=True
)
```

### Different ViT Variants

```yaml
# In configs/default.yaml
model:
  name: "vit_small_patch16_224"  # Smaller model for faster training
  # or: "vit_large_patch16_224"  # Larger model for better performance
```

## 📚 References

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) - Vision Transformer
- [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) - Adapter modules
- [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175) - Few-shot method
- [Meta-Learning: A Survey](https://arxiv.org/abs/1810.03548) - Few-shot learning overview

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [timm](https://github.com/huggingface/pytorch-image-models) for pre-trained ViT models
- Mini-ImageNet dataset creators
- Few-shot learning research community
