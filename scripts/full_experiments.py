"""
Comprehensive Few-Shot Learning Experiments
============================================
Models: ViT-Small, ResNet-50
Datasets: CUB-200 (train) → Mini-ImageNet (retention), Flowers-102 (train) → Mini-ImageNet (retention)
Methods: Baseline (frozen), Adapters, LoRA, BitFit, Fine-tune

Run: python scripts/full_experiments.py --all
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms, datasets
import random
import numpy as np
from torch.amp import autocast, GradScaler
import argparse
import os
from collections import defaultdict
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# ADAPTER IMPLEMENTATIONS
# =============================================================================

class BottleneckAdapter(nn.Module):
    """Standard bottleneck adapter for ViT (linear down-up with residual)"""
    def __init__(self, dim, hidden_dim=64):
        super().__init__()
        self.down = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    
    def forward(self, x):
        return x + self.up(self.act(self.down(x)))


class LoRALayer(nn.Module):
    """LoRA: Low-Rank Adaptation for attention matrices"""
    def __init__(self, in_dim, out_dim, rank=8):
        super().__init__()
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
        self.scale = 1.0
    
    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scale


class ConvAdapter(nn.Module):
    """Conv adapter for ResNet (1x1 conv bottleneck with residual)"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.down = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
    
    def forward(self, x):
        return x + self.up(self.act(self.bn(self.down(x))))


# =============================================================================
# MODEL WRAPPERS
# =============================================================================

class ViTBaseline(nn.Module):
    """Frozen ViT baseline"""
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        for p in self.vit.parameters():
            p.requires_grad = False
    
    def forward(self, x):
        return self.vit.forward_features(x)[:, 0]
    
    def trainable_params(self):
        return []


class ViTWithAdapters(nn.Module):
    """ViT with bottleneck adapters after each block"""
    def __init__(self, adapter_dim=64):
        super().__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        for p in self.vit.parameters():
            p.requires_grad = False
        
        self.adapters = nn.ModuleList([BottleneckAdapter(384, adapter_dim) for _ in range(12)])
    
    def forward(self, x):
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        for i, block in enumerate(self.vit.blocks):
            x = block(x)
            x = self.adapters[i](x)
        x = self.vit.norm(x)
        return x[:, 0]
    
    def trainable_params(self):
        return self.adapters.parameters()


class ViTWithLoRA(nn.Module):
    """ViT with LoRA on attention qkv projections"""
    def __init__(self, rank=8):
        super().__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        for p in self.vit.parameters():
            p.requires_grad = False
        
        # Add LoRA to each attention block's qkv projection
        self.lora_layers = nn.ModuleList()
        for block in self.vit.blocks:
            lora = LoRALayer(384, 384 * 3, rank=rank)  # qkv is 3x dim
            self.lora_layers.append(lora)
            # Store original forward
            block._original_qkv = block.attn.qkv
    
    def forward(self, x):
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        
        for i, block in enumerate(self.vit.blocks):
            # Manual attention with LoRA
            B, N, C = x.shape
            qkv = block.attn.qkv(x) + self.lora_layers[i](x)
            qkv = qkv.reshape(B, N, 3, block.attn.num_heads, C // block.attn.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            
            attn = (q @ k.transpose(-2, -1)) * block.attn.scale
            attn = attn.softmax(dim=-1)
            attn = block.attn.attn_drop(attn)
            
            x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x_attn = block.attn.proj(x_attn)
            x_attn = block.attn.proj_drop(x_attn)
            
            x = x + block.drop_path1(block.ls1(x_attn))
            x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
        
        x = self.vit.norm(x)
        return x[:, 0]
    
    def trainable_params(self):
        return self.lora_layers.parameters()


class ViTBitFit(nn.Module):
    """ViT with only bias terms trainable (BitFit)"""
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        
        # Freeze all, then unfreeze biases
        for p in self.vit.parameters():
            p.requires_grad = False
        for name, p in self.vit.named_parameters():
            if 'bias' in name:
                p.requires_grad = True
    
    def forward(self, x):
        return self.vit.forward_features(x)[:, 0]
    
    def trainable_params(self):
        return [p for p in self.vit.parameters() if p.requires_grad]


class ViTFinetune(nn.Module):
    """ViT with last 4 blocks fine-tuned"""
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        
        # Freeze all except last 4 blocks
        for p in self.vit.parameters():
            p.requires_grad = False
        for i in range(8, 12):
            for p in self.vit.blocks[i].parameters():
                p.requires_grad = True
        for p in self.vit.norm.parameters():
            p.requires_grad = True
    
    def forward(self, x):
        return self.vit.forward_features(x)[:, 0]
    
    def trainable_params(self):
        return [p for p in self.vit.parameters() if p.requires_grad]


class ResNetBaseline(nn.Module):
    """Frozen ResNet baseline"""
    def __init__(self):
        super().__init__()
        self.resnet = timm.create_model('resnet50', pretrained=True)
        self.resnet.fc = nn.Identity()
        for p in self.resnet.parameters():
            p.requires_grad = False
    
    def forward(self, x):
        x = self.resnet.forward_features(x)
        return x.view(x.size(0), -1)  # Flatten
    
    def trainable_params(self):
        return []


class ResNetWithAdapters(nn.Module):
    """ResNet with conv adapters after each block"""
    def __init__(self, reduction=16):
        super().__init__()
        self.resnet = timm.create_model('resnet50', pretrained=True)
        self.resnet.fc = nn.Identity()
        for p in self.resnet.parameters():
            p.requires_grad = False
        
        self.adapters = nn.ModuleDict()
        layer_channels = {'layer1': 256, 'layer2': 512, 'layer3': 1024, 'layer4': 2048}
        
        for name, channels in layer_channels.items():
            layer = getattr(self.resnet, name)
            for i in range(len(layer)):
                self.adapters[f'{name}_{i}'] = ConvAdapter(channels, reduction)
    
    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.act1(x)
        x = self.resnet.maxpool(x)
        
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self.resnet, layer_name)
            for i, block in enumerate(layer):
                x = block(x)
                x = self.adapters[f'{layer_name}_{i}'](x)
        
        x = self.resnet.global_pool(x)
        return x.view(x.size(0), -1)  # Flatten
    
    def trainable_params(self):
        return self.adapters.parameters()


class ResNetBitFit(nn.Module):
    """ResNet with only bias terms trainable"""
    def __init__(self):
        super().__init__()
        self.resnet = timm.create_model('resnet50', pretrained=True)
        self.resnet.fc = nn.Identity()
        
        for p in self.resnet.parameters():
            p.requires_grad = False
        for name, p in self.resnet.named_parameters():
            if 'bias' in name:
                p.requires_grad = True
    
    def forward(self, x):
        x = self.resnet.forward_features(x)
        return x.view(x.size(0), -1)  # Flatten
    
    def trainable_params(self):
        return [p for p in self.resnet.parameters() if p.requires_grad]


class ResNetFinetune(nn.Module):
    """ResNet with last 2 layers fine-tuned"""
    def __init__(self):
        super().__init__()
        self.resnet = timm.create_model('resnet50', pretrained=True)
        self.resnet.fc = nn.Identity()
        
        for p in self.resnet.parameters():
            p.requires_grad = False
        for p in self.resnet.layer3.parameters():
            p.requires_grad = True
        for p in self.resnet.layer4.parameters():
            p.requires_grad = True
    
    def forward(self, x):
        x = self.resnet.forward_features(x)
        return x.view(x.size(0), -1)  # Flatten
    
    def trainable_params(self):
        return [p for p in self.resnet.parameters() if p.requires_grad]


# =============================================================================
# DATA UTILITIES
# =============================================================================

def get_transforms():
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    train_aug = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform, train_aug


def group_by_class(dataset):
    groups = {}
    for idx, (_, label) in enumerate(dataset.samples):
        if label not in groups:
            groups[label] = []
        groups[label].append(idx)
    return groups


def sample_episode(dataset, class_imgs, n_way=5, k_shot=1, q_query=15):
    classes = random.sample(list(class_imgs.keys()), n_way)
    support, query, query_labels = [], [], []
    
    for ci, cls in enumerate(classes):
        indices = random.sample(class_imgs[cls], min(k_shot + q_query, len(class_imgs[cls])))
        for idx in indices[:k_shot]:
            img, _ = dataset[idx]
            support.append(img)
        for idx in indices[k_shot:k_shot + q_query]:
            img, _ = dataset[idx]
            query.append(img)
            query_labels.append(ci)
    
    return torch.stack(support), torch.stack(query), torch.tensor(query_labels)


def download_flowers102(data_root='data/flowers102'):
    """Download and organize Flowers-102 dataset"""
    import urllib.request
    import tarfile
    import scipy.io
    
    os.makedirs(data_root, exist_ok=True)
    
    # Check if already prepared
    if os.path.exists(os.path.join(data_root, 'train')) and \
       os.path.exists(os.path.join(data_root, 'test')):
        print("Flowers-102 already prepared.")
        return
    
    print("Downloading Flowers-102...")
    
    # Download images
    img_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
    img_path = os.path.join(data_root, "102flowers.tgz")
    if not os.path.exists(img_path):
        urllib.request.urlretrieve(img_url, img_path)
    
    # Download labels
    label_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"
    label_path = os.path.join(data_root, "imagelabels.mat")
    if not os.path.exists(label_path):
        urllib.request.urlretrieve(label_url, label_path)
    
    # Extract
    print("Extracting...")
    with tarfile.open(img_path, 'r:gz') as tar:
        tar.extractall(data_root)
    
    # Load labels
    labels = scipy.io.loadmat(label_path)['labels'][0]
    
    # Organize into train/test (first 70 classes for train, rest for test)
    print("Organizing splits...")
    train_classes = set(range(1, 71))  # Classes 1-70
    test_classes = set(range(71, 103))  # Classes 71-102
    
    for split, class_set in [('train', train_classes), ('test', test_classes)]:
        split_dir = os.path.join(data_root, split)
        os.makedirs(split_dir, exist_ok=True)
        
        for cls in class_set:
            cls_dir = os.path.join(split_dir, f'class_{cls:03d}')
            os.makedirs(cls_dir, exist_ok=True)
    
    # Move images
    jpg_dir = os.path.join(data_root, 'jpg')
    for i, label in enumerate(labels):
        img_name = f'image_{i+1:05d}.jpg'
        src = os.path.join(jpg_dir, img_name)
        
        if label in train_classes:
            dst_dir = os.path.join(data_root, 'train', f'class_{label:03d}')
        else:
            dst_dir = os.path.join(data_root, 'test', f'class_{label:03d}')
        
        dst = os.path.join(dst_dir, img_name)
        if os.path.exists(src) and not os.path.exists(dst):
            os.rename(src, dst)
    
    print("Flowers-102 ready!")


def download_stanford_cars(data_root='data/stanford_cars'):
    """Download and organize Stanford Cars dataset - using FGVC Aircraft as alternative"""
    import urllib.request
    import tarfile
    import shutil
    
    # Stanford Cars servers are often down, use FGVC Aircraft instead
    # Both are fine-grained vehicle recognition datasets
    data_root = 'data/fgvc_aircraft'  # Redirect to aircraft
    os.makedirs(data_root, exist_ok=True)
    
    # Check if already prepared
    if os.path.exists(os.path.join(data_root, 'train')) and \
       os.path.exists(os.path.join(data_root, 'test')):
        print("FGVC Aircraft already prepared.")
        return data_root
    
    print("Downloading FGVC Aircraft (alternative to Stanford Cars)...")
    
    try:
        url = "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz"
        tar_path = os.path.join(data_root, "fgvc-aircraft.tar.gz")
        
        if not os.path.exists(tar_path):
            print("  Downloading...")
            urllib.request.urlretrieve(url, tar_path)
        
        print("Extracting...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(data_root)
        
        # Read variant labels (100 classes)
        base = os.path.join(data_root, 'fgvc-aircraft-2013b', 'data')
        
        # Create train/test splits
        for split in ['train', 'test']:
            os.makedirs(os.path.join(data_root, split), exist_ok=True)
        
        # Read images_variant_train/test.txt
        train_classes = set()
        test_classes = set()
        
        with open(os.path.join(base, 'images_variant_train.txt')) as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    img_id, variant = parts
                    train_classes.add(variant)
        
        with open(os.path.join(base, 'images_variant_test.txt')) as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    img_id, variant = parts
                    test_classes.add(variant)
        
        # Use train variants for our train, test variants for our test
        all_classes = sorted(train_classes | test_classes)
        class_to_idx = {c: i for i, c in enumerate(all_classes)}
        
        # Process train images
        print("Organizing train split...")
        with open(os.path.join(base, 'images_variant_train.txt')) as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    img_id, variant = parts
                    cls_idx = class_to_idx[variant]
                    cls_dir = os.path.join(data_root, 'train', f'class_{cls_idx:03d}')
                    os.makedirs(cls_dir, exist_ok=True)
                    src = os.path.join(base, 'images', f'{img_id}.jpg')
                    dst = os.path.join(cls_dir, f'{img_id}.jpg')
                    if os.path.exists(src) and not os.path.exists(dst):
                        shutil.copy2(src, dst)
        
        # Process test images  
        print("Organizing test split...")
        with open(os.path.join(base, 'images_variant_test.txt')) as f:
            for line in f:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    img_id, variant = parts
                    cls_idx = class_to_idx[variant]
                    cls_dir = os.path.join(data_root, 'test', f'class_{cls_idx:03d}')
                    os.makedirs(cls_dir, exist_ok=True)
                    src = os.path.join(base, 'images', f'{img_id}.jpg')
                    dst = os.path.join(cls_dir, f'{img_id}.jpg')
                    if os.path.exists(src) and not os.path.exists(dst):
                        shutil.copy2(src, dst)
        
        print("FGVC Aircraft ready!")
        return data_root
        
    except Exception as e:
        print(f"Error downloading Aircraft: {e}")
        raise


# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================

def train_episodic(model, train_dataset, train_classes, n_episodes=1500, lr=1e-3):
    """Train model with episodic learning"""
    trainable = list(model.trainable_params())
    if not trainable:
        return model  # Nothing to train (baseline)
    
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scaler = GradScaler('cuda')
    
    model.train()
    for ep in range(n_episodes):
        s, q, l = sample_episode(train_dataset, train_classes, 5, 1, 10)
        s, q, l = s.to(device), q.to(device), l.to(device)
        
        optimizer.zero_grad()
        with autocast('cuda'):
            sf, qf = model(s), model(q)
            proto = sf.view(5, 1, -1).mean(1)
            logits = -torch.cdist(qf, proto) / 10.0
            loss = F.cross_entropy(logits, l)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    
    return model


def evaluate_fewshot(model, dataset, class_imgs, n_episodes=100):
    """Evaluate few-shot accuracy"""
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for _ in range(n_episodes):
            s, q, l = sample_episode(dataset, class_imgs, 5, 1, 15)
            s, q, l = s.to(device), q.to(device), l.to(device)
            
            with autocast('cuda'):
                sf, qf = model(s), model(q)
                proto = sf.view(5, 1, -1).mean(1)
                pred = torch.cdist(qf, proto).argmin(1)
                correct += (pred == l).sum().item()
                total += l.size(0)
    
    return 100 * correct / total


def count_params(model):
    """Count trainable parameters"""
    trainable = list(model.trainable_params())
    return sum(p.numel() for p in trainable)


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

def run_experiment(model_name, method, train_dataset, train_classes, 
                   test_dataset, test_classes, retention_dataset, retention_classes,
                   seed=42):
    """Run a single experiment configuration"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # Create model
    if model_name == 'vit':
        if method == 'baseline':
            model = ViTBaseline()
        elif method == 'adapters':
            model = ViTWithAdapters(adapter_dim=64)
        elif method == 'lora':
            model = ViTWithLoRA(rank=8)
        elif method == 'bitfit':
            model = ViTBitFit()
        elif method == 'finetune':
            model = ViTFinetune()
    elif model_name == 'resnet':
        if method == 'baseline':
            model = ResNetBaseline()
        elif method == 'adapters':
            model = ResNetWithAdapters(reduction=16)
        elif method == 'bitfit':
            model = ResNetBitFit()
        elif method == 'finetune':
            model = ResNetFinetune()
        elif method == 'lora':
            # LoRA not standard for ResNet, use adapters instead
            model = ResNetWithAdapters(reduction=16)
    
    model = model.to(device)
    n_params = count_params(model)
    
    # Train
    model = train_episodic(model, train_dataset, train_classes, n_episodes=1500)
    
    # Evaluate
    task_acc = evaluate_fewshot(model, test_dataset, test_classes)
    retention_acc = evaluate_fewshot(model, retention_dataset, retention_classes)
    
    del model
    torch.cuda.empty_cache()
    
    return {
        'task_acc': task_acc,
        'retention_acc': retention_acc,
        'params': n_params
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--vit-only', action='store_true', help='Run ViT experiments only')
    parser.add_argument('--resnet-only', action='store_true', help='Run ResNet experiments only')
    parser.add_argument('--cub-only', action='store_true', help='Run CUB experiments only')
    parser.add_argument('--flowers-only', action='store_true', help='Run Flowers experiments only')
    parser.add_argument('--cars-only', action='store_true', help='Run Cars experiments only')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--output', type=str, default='results/full_experiments.json')
    args = parser.parse_args()
    
    # Setup data
    transform, train_aug = get_transforms()
    
    print("Loading datasets...")
    
    # Mini-ImageNet (retention test)
    mini_test = datasets.ImageFolder('data/mini_imagenet/test', transform=transform)
    mini_classes = group_by_class(mini_test)
    
    # CUB-200
    cub_train = datasets.ImageFolder('data/cub_200/train', transform=train_aug)
    cub_test = datasets.ImageFolder('data/cub_200/test', transform=transform)
    cub_train_classes = group_by_class(cub_train)
    cub_test_classes = group_by_class(cub_test)
    
    # Flowers-102
    download_flowers102('data/flowers102')
    flowers_train = datasets.ImageFolder('data/flowers102/train', transform=train_aug)
    flowers_test = datasets.ImageFolder('data/flowers102/test', transform=transform)
    flowers_train_classes = group_by_class(flowers_train)
    flowers_test_classes = group_by_class(flowers_test)
    
    # FGVC Aircraft (alternative to Stanford Cars)
    aircraft_root = download_stanford_cars('data/stanford_cars')  # Returns actual path
    aircraft_train = datasets.ImageFolder(os.path.join(aircraft_root, 'train'), transform=train_aug)
    aircraft_test = datasets.ImageFolder(os.path.join(aircraft_root, 'test'), transform=transform)
    aircraft_train_classes = group_by_class(aircraft_train)
    aircraft_test_classes = group_by_class(aircraft_test)
    
    print(f"Mini-ImageNet test: {len(mini_test)} images, {len(mini_classes)} classes")
    print(f"CUB train: {len(cub_train)} images, {len(cub_train_classes)} classes")
    print(f"Flowers train: {len(flowers_train)} images, {len(flowers_train_classes)} classes")
    print(f"Aircraft train: {len(aircraft_train)} images, {len(aircraft_train_classes)} classes")
    
    # Compute baselines first
    print("\n" + "="*70)
    print("Computing baselines (frozen models on Mini-ImageNet)...")
    print("="*70)
    
    vit_baseline = ViTBaseline().to(device)
    vit_baseline_acc = evaluate_fewshot(vit_baseline, mini_test, mini_classes)
    del vit_baseline
    torch.cuda.empty_cache()
    print(f"ViT Baseline Mini-IN: {vit_baseline_acc:.1f}%")
    
    resnet_baseline = ResNetBaseline().to(device)
    resnet_baseline_acc = evaluate_fewshot(resnet_baseline, mini_test, mini_classes)
    del resnet_baseline
    torch.cuda.empty_cache()
    print(f"ResNet Baseline Mini-IN: {resnet_baseline_acc:.1f}%")
    
    # Define experiment matrix
    models = ['vit', 'resnet'] if args.all or (not args.vit_only and not args.resnet_only) else \
             ['vit'] if args.vit_only else ['resnet']
    
    datasets_config = {
        'cub': (cub_train, cub_train_classes, cub_test, cub_test_classes),
        'flowers': (flowers_train, flowers_train_classes, flowers_test, flowers_test_classes),
        'aircraft': (aircraft_train, aircraft_train_classes, aircraft_test, aircraft_test_classes)
    }
    
    if args.cub_only:
        datasets_config = {'cub': datasets_config['cub']}
    elif args.flowers_only:
        datasets_config = {'flowers': datasets_config['flowers']}
    elif args.cars_only:
        datasets_config = {'aircraft': datasets_config['aircraft']}
    
    methods = ['baseline', 'adapters', 'lora', 'bitfit', 'finetune']
    
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    baselines = {'vit': vit_baseline_acc, 'resnet': resnet_baseline_acc}
    
    # Run experiments
    total_runs = len(models) * len(datasets_config) * len(methods) * len(args.seeds)
    run_count = 0
    
    for model_name in models:
        for dataset_name, (train_ds, train_cls, test_ds, test_cls) in datasets_config.items():
            for method in methods:
                # Skip LoRA for ResNet
                if model_name == 'resnet' and method == 'lora':
                    continue
                
                print(f"\n{'='*70}")
                print(f"Running: {model_name.upper()} + {method.upper()} on {dataset_name.upper()}")
                print(f"{'='*70}")
                
                for seed in args.seeds:
                    run_count += 1
                    print(f"  Seed {seed} ({run_count}/{total_runs})...", end=' ', flush=True)
                    
                    result = run_experiment(
                        model_name, method,
                        train_ds, train_cls,
                        test_ds, test_cls,
                        mini_test, mini_classes,
                        seed=seed
                    )
                    
                    results[model_name][dataset_name][method].append(result)
                    print(f"Task={result['task_acc']:.1f}%, Retention={result['retention_acc']:.1f}%")
    
    # Print summary
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    
    for model_name in models:
        print(f"\n{'='*50}")
        print(f"  {model_name.upper()} (Baseline Mini-IN: {baselines[model_name]:.1f}%)")
        print(f"{'='*50}")
        
        for dataset_name in datasets_config.keys():
            print(f"\n  Dataset: {dataset_name.upper()}")
            print(f"  {'Method':<12} | {'Params':>10} | {'Task Acc':>12} | {'Retention':>12} | {'Retained%':>10}")
            print(f"  {'-'*12}-+-{'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*10}")
            
            for method in methods:
                if model_name == 'resnet' and method == 'lora':
                    continue
                
                method_results = results[model_name][dataset_name][method]
                if not method_results:
                    continue
                
                task_accs = [r['task_acc'] for r in method_results]
                ret_accs = [r['retention_acc'] for r in method_results]
                params = method_results[0]['params']
                
                task_mean, task_std = np.mean(task_accs), np.std(task_accs)
                ret_mean, ret_std = np.mean(ret_accs), np.std(ret_accs)
                retained_pct = 100 * ret_mean / baselines[model_name]
                
                print(f"  {method:<12} | {params:>10,} | {task_mean:>5.1f}±{task_std:>4.1f}% | {ret_mean:>5.1f}±{ret_std:>4.1f}% | {retained_pct:>8.1f}%")
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump({
            'baselines': baselines,
            'results': {m: {d: {mth: results[m][d][mth] for mth in methods} 
                          for d in datasets_config.keys()} 
                       for m in models}
        }, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
