#!/usr/bin/env python3
"""
=============================================================================
COMPREHENSIVE EXPERIMENTS FOR PAPER:
"Parameter-Efficient Adaptation Prevents Catastrophic Forgetting 
 in Few-Shot Visual Recognition"
=============================================================================

Experiment Matrix:
- 2 Models: ViT-Small/16, ResNet-50
- 5 Methods: Baseline, Adapters, LoRA, BitFit, Fine-tune  
- 3 Datasets: CUB-200, Flowers-102, FGVC-Aircraft
- 3 Seeds: 42, 123, 456
- Metrics: New Task Accuracy, Original Task Retention

Total: ~80 experiment configurations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms, datasets
import random
import numpy as np
from torch.amp import autocast, GradScaler
import os
import json
import time
from datetime import datetime
from collections import defaultdict

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'seeds': [42, 123, 456],
    'n_way': 5,
    'k_shot': 1,
    'q_query': 15,
    'train_episodes': 1500,
    'eval_episodes': 200,
    'lr': 1e-3,
    'weight_decay': 0.01,
    'temperature': 10.0,
    'vit_adapter_dim': 64,
    'lora_rank': 8,
    'resnet_adapter_reduction': 16,
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# ADAPTER MODULES
# =============================================================================

class BottleneckAdapter(nn.Module):
    """Bottleneck adapter for transformers: down-project, nonlinearity, up-project"""
    def __init__(self, dim, hidden_dim=64):
        super().__init__()
        self.down = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim)
        # Initialize to near-identity
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    
    def forward(self, x):
        return x + self.up(self.act(self.down(x)))


class LoRALayer(nn.Module):
    """Low-Rank Adaptation layer"""
    def __init__(self, in_dim, out_dim, rank=8):
        super().__init__()
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        return self.lora_B(self.lora_A(x))


class ConvAdapter(nn.Module):
    """Convolutional adapter for CNNs"""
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
# MODEL CLASSES
# =============================================================================

class ViTModel(nn.Module):
    """ViT-Small/16 with configurable adaptation method"""
    def __init__(self, method='baseline', adapter_dim=64, lora_rank=8):
        super().__init__()
        self.method = method
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=True)
        self.vit.head = nn.Identity()
        self.embed_dim = 384
        
        # Freeze backbone
        for p in self.vit.parameters():
            p.requires_grad = False
        
        # Initialize method-specific modules
        self.adapters = None
        self.lora_layers = None
        
        if method == 'adapters':
            self.adapters = nn.ModuleList([
                BottleneckAdapter(self.embed_dim, adapter_dim) 
                for _ in range(12)
            ])
        
        elif method == 'lora':
            # Only 6 LoRA layers to save memory
            self.lora_layers = nn.ModuleList([
                LoRALayer(self.embed_dim, self.embed_dim * 3, rank=lora_rank)
                for _ in range(6)
            ])
        
        elif method == 'bitfit':
            for name, p in self.vit.named_parameters():
                if 'bias' in name:
                    p.requires_grad = True
        
        elif method == 'finetune':
            # Unfreeze last 4 transformer blocks
            for i in range(8, 12):
                for p in self.vit.blocks[i].parameters():
                    p.requires_grad = True
            for p in self.vit.norm.parameters():
                p.requires_grad = True
    
    def forward(self, x):
        if self.method in ['baseline', 'bitfit', 'finetune']:
            return self.vit.forward_features(x)[:, 0]
        
        elif self.method == 'adapters':
            x = self.vit.patch_embed(x)
            x = self.vit._pos_embed(x)
            x = self.vit.patch_drop(x)
            x = self.vit.norm_pre(x)
            for i, block in enumerate(self.vit.blocks):
                x = block(x)
                x = self.adapters[i](x)
            x = self.vit.norm(x)
            return x[:, 0]
        
        elif self.method == 'lora':
            x = self.vit.patch_embed(x)
            x = self.vit._pos_embed(x)
            x = self.vit.patch_drop(x)
            x = self.vit.norm_pre(x)
            for i, block in enumerate(self.vit.blocks):
                # Standard block forward (LoRA applied only to first few blocks to save memory)
                if i < 6:  # Apply LoRA only to first 6 blocks
                    # IMPORTANT: Apply norm1 before attention (this was missing!)
                    x_norm = block.norm1(x)
                    B, N, C = x_norm.shape
                    qkv = block.attn.qkv(x_norm) + self.lora_layers[i](x_norm)
                    qkv = qkv.reshape(B, N, 3, block.attn.num_heads, C // block.attn.num_heads)
                    qkv = qkv.permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    attn = (q @ k.transpose(-2, -1)) * block.attn.scale
                    attn = attn.softmax(dim=-1)
                    attn = block.attn.attn_drop(attn)
                    x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
                    x_attn = block.attn.proj(x_attn)
                    x_attn = block.attn.proj_drop(x_attn)
                    x = x + block.drop_path1(block.ls1(x_attn))
                    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
                else:
                    x = block(x)  # Standard forward for remaining blocks
            x = self.vit.norm(x)
            return x[:, 0]
    
    def trainable_parameters(self):
        if self.method == 'adapters':
            return self.adapters.parameters()
        elif self.method == 'lora':
            return self.lora_layers.parameters()
        else:
            return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable_params(self):
        return sum(p.numel() for p in self.trainable_parameters())


class ResNetModel(nn.Module):
    """ResNet-50 with configurable adaptation method"""
    def __init__(self, method='baseline', adapter_reduction=16):
        super().__init__()
        self.method = method
        self.resnet = timm.create_model('resnet50', pretrained=True)
        self.resnet.fc = nn.Identity()
        
        # Freeze backbone
        for p in self.resnet.parameters():
            p.requires_grad = False
        
        self.adapters = None
        
        if method == 'adapters':
            self.adapters = nn.ModuleDict()
            layer_channels = {'layer1': 256, 'layer2': 512, 'layer3': 1024, 'layer4': 2048}
            for name, channels in layer_channels.items():
                layer = getattr(self.resnet, name)
                for i in range(len(layer)):
                    self.adapters[f'{name}_{i}'] = ConvAdapter(channels, adapter_reduction)
        
        elif method == 'bitfit':
            for name, p in self.resnet.named_parameters():
                if 'bias' in name:
                    p.requires_grad = True
        
        elif method == 'finetune':
            for p in self.resnet.layer3.parameters():
                p.requires_grad = True
            for p in self.resnet.layer4.parameters():
                p.requires_grad = True
    
    def forward(self, x):
        if self.method == 'adapters':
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
            return x.view(x.size(0), -1)
        else:
            x = self.resnet.forward_features(x)
            return x.view(x.size(0), -1)
    
    def trainable_parameters(self):
        if self.method == 'adapters':
            return self.adapters.parameters()
        else:
            return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable_params(self):
        return sum(p.numel() for p in self.trainable_parameters())


# =============================================================================
# DATA UTILITIES
# =============================================================================

def get_transforms():
    """Get train and test transforms"""
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    return train_transform, test_transform


def group_images_by_class(dataset):
    """Group dataset indices by class label"""
    groups = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        groups[label].append(idx)
    return dict(groups)


def sample_episode(dataset, class_groups, n_way, k_shot, q_query):
    """Sample a few-shot episode"""
    classes = random.sample(list(class_groups.keys()), n_way)
    support_images, query_images, query_labels = [], [], []
    
    for class_idx, cls in enumerate(classes):
        indices = random.sample(
            class_groups[cls], 
            min(k_shot + q_query, len(class_groups[cls]))
        )
        
        for idx in indices[:k_shot]:
            img, _ = dataset[idx]
            support_images.append(img)
        
        for idx in indices[k_shot:k_shot + q_query]:
            img, _ = dataset[idx]
            query_images.append(img)
            query_labels.append(class_idx)
    
    return (
        torch.stack(support_images),
        torch.stack(query_images),
        torch.tensor(query_labels)
    )


def load_all_datasets():
    """Load all datasets"""
    train_transform, test_transform = get_transforms()
    
    datasets_dict = {}
    
    # Mini-ImageNet (retention test)
    print("Loading Mini-ImageNet...")
    mini_test = datasets.ImageFolder('data/mini_imagenet/test', transform=test_transform)
    datasets_dict['mini_imagenet'] = {
        'test': mini_test,
        'test_classes': group_images_by_class(mini_test),
    }
    
    # CUB-200-2011
    print("Loading CUB-200...")
    cub_train = datasets.ImageFolder('data/cub_200/train', transform=train_transform)
    cub_test = datasets.ImageFolder('data/cub_200/test', transform=test_transform)
    datasets_dict['cub'] = {
        'train': cub_train,
        'test': cub_test,
        'train_classes': group_images_by_class(cub_train),
        'test_classes': group_images_by_class(cub_test),
    }
    
    # Flowers-102
    print("Loading Flowers-102...")
    flowers_train = datasets.ImageFolder('data/flowers102/train', transform=train_transform)
    flowers_test = datasets.ImageFolder('data/flowers102/test', transform=test_transform)
    datasets_dict['flowers'] = {
        'train': flowers_train,
        'test': flowers_test,
        'train_classes': group_images_by_class(flowers_train),
        'test_classes': group_images_by_class(flowers_test),
    }
    
    # FGVC-Aircraft
    print("Loading FGVC-Aircraft...")
    aircraft_train = datasets.ImageFolder('data/fgvc_aircraft/train', transform=train_transform)
    aircraft_test = datasets.ImageFolder('data/fgvc_aircraft/test', transform=test_transform)
    datasets_dict['aircraft'] = {
        'train': aircraft_train,
        'test': aircraft_test,
        'train_classes': group_images_by_class(aircraft_train),
        'test_classes': group_images_by_class(aircraft_test),
    }
    
    return datasets_dict


# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================

def train_episodic(model, dataset, class_groups, config):
    """Train model using episodic prototypical learning"""
    params = list(model.trainable_parameters())
    if not params:
        return  # Nothing to train (baseline)
    
    optimizer = torch.optim.AdamW(params, lr=config['lr'], weight_decay=config['weight_decay'])
    scaler = GradScaler('cuda')
    
    model.train()
    
    for episode in range(config['train_episodes']):
        support, query, labels = sample_episode(
            dataset, class_groups, 
            config['n_way'], config['k_shot'], 5  # Reduced queries to save memory
        )
        support = support.to(device)
        query = query.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast('cuda'):
            # Compute prototypes
            support_features = model(support)
            query_features = model(query)
            
            prototypes = support_features.view(config['n_way'], config['k_shot'], -1).mean(1)
            
            # Prototypical loss
            distances = torch.cdist(query_features, prototypes)
            logits = -distances / config['temperature']
            loss = F.cross_entropy(logits, labels)
        
        scaler.scale(loss).backward()
        # --- DEBUG: inspect gradients for trainable params (LoRA or adapters) ---
        try:
            total_grad_norm = 0.0
            count = 0
            for p in params:
                if p.grad is not None:
                    gnorm = p.grad.detach().norm().item()
                    total_grad_norm += gnorm
                    count += 1
            avg = (total_grad_norm / count) if count > 0 else 0.0
            print(f"DEBUG: grads count={count} avg_grad_norm={avg:.6f}")
        except Exception as e:
            print("DEBUG: gradient inspection failed:", e)
        scaler.step(optimizer)
        scaler.update()
        
        # Clear cache periodically
        if episode % 100 == 0:
            torch.cuda.empty_cache()


def evaluate_fewshot(model, dataset, class_groups, config):
    """Evaluate few-shot accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for ep in range(config['eval_episodes']):
            support, query, labels = sample_episode(
                dataset, class_groups,
                config['n_way'], config['k_shot'], config['q_query']
            )
            support = support.to(device)
            query = query.to(device)
            labels = labels.to(device)
            
            with autocast('cuda'):
                support_features = model(support)
                query_features = model(query)
                
                prototypes = support_features.view(config['n_way'], config['k_shot'], -1).mean(1)
                
                distances = torch.cdist(query_features, prototypes)
                predictions = distances.argmin(dim=1)
                
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
            
            # Clear cache periodically
            if ep % 50 == 0:
                torch.cuda.empty_cache()
    
    return 100.0 * correct / total


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

def run_single_experiment(model_type, method, train_data, test_data, retention_data, 
                          config, seed):
    """Run a single experiment configuration"""
    # Set random seeds
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # Create model
    if model_type == 'vit':
        model = ViTModel(
            method=method,
            adapter_dim=config['vit_adapter_dim'],
            lora_rank=config['lora_rank']
        )
    else:  # resnet
        if method == 'lora':
            # LoRA not applicable to ResNet, skip
            return None
        model = ResNetModel(
            method=method,
            adapter_reduction=config['resnet_adapter_reduction']
        )
    
    model = model.to(device)
    n_params = model.count_trainable_params()
    # --- DEBUG: inspect trainable parameters (LoRA) ---
    if model.method == 'lora':
        print("DEBUG: model.method =", model.method)
        try:
            print("DEBUG: count_trainable_params() =", n_params)
        except Exception:
            pass
        tp = list(model.trainable_parameters())
        print("DEBUG: len(trainable param tensors) =", len(tp))
        # map parameter objects back to names (if possible)
        named = dict(model.named_parameters())
        for i, p in enumerate(tp[:50]):
            pname = None
            for n, q in named.items():
                if q is p:
                    pname = n
                    break
            s = tuple(p.shape)
            print(f"DEBUG: param[{i}] name={pname} shape={s} requires_grad={p.requires_grad} sum_abs={p.detach().abs().sum():.6f}")
        print("DEBUG: end param list\n")
    
    # Train
    train_episodic(
        model, 
        train_data['dataset'], 
        train_data['classes'],
        config
    )
    
    # Evaluate on new task
    task_acc = evaluate_fewshot(
        model,
        test_data['dataset'],
        test_data['classes'],
        config
    )
    
    # Evaluate retention on original task
    retention_acc = evaluate_fewshot(
        model,
        retention_data['dataset'],
        retention_data['classes'],
        config
    )
    
    # Cleanup
    del model
    torch.cuda.empty_cache()
    
    return {
        'task_acc': task_acc,
        'retention_acc': retention_acc,
        'n_params': n_params,
    }


def run_all_experiments(config):
    """Run all experiments"""
    print("\n" + "="*80)
    print("COMPREHENSIVE EXPERIMENTS FOR PAPER")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config: {json.dumps(config, indent=2)}")
    print("="*80 + "\n")
    
    # Load datasets
    datasets_dict = load_all_datasets()
    
    # Compute baselines
    print("\n" + "="*60)
    print("Computing Baseline Accuracies (Frozen Models)")
    print("="*60)
    
    baselines = {}
    for model_type in ['vit', 'resnet']:
        if model_type == 'vit':
            model = ViTModel(method='baseline')
        else:
            model = ResNetModel(method='baseline')
        model = model.to(device)
        
        acc = evaluate_fewshot(
            model,
            datasets_dict['mini_imagenet']['test'],
            datasets_dict['mini_imagenet']['test_classes'],
            config
        )
        baselines[model_type] = acc
        print(f"{model_type.upper()} baseline on Mini-ImageNet: {acc:.1f}%")
        
        del model
        torch.cuda.empty_cache()
    
    # Define experiment matrix
    model_types = ['vit', 'resnet']
    methods = ['baseline', 'adapters', 'lora', 'bitfit', 'finetune']
    train_datasets = ['cub', 'flowers', 'aircraft']
    
    # Run experiments
    all_results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    total_experiments = len(model_types) * len(train_datasets) * len(methods) * len(config['seeds'])
    # Subtract ResNet+LoRA combinations (not applicable)
    total_experiments -= len(train_datasets) * len(config['seeds'])
    
    exp_count = 0
    start_time = time.time()
    
    for model_type in model_types:
        for dataset_name in train_datasets:
            for method in methods:
                # Skip LoRA for ResNet
                if model_type == 'resnet' and method == 'lora':
                    continue
                
                print(f"\n{'='*60}")
                print(f"{model_type.upper()} + {method.upper()} on {dataset_name.upper()}")
                print(f"{'='*60}")
                
                for seed in config['seeds']:
                    exp_count += 1
                    elapsed = time.time() - start_time
                    eta = (elapsed / exp_count) * (total_experiments - exp_count) if exp_count > 0 else 0
                    
                    print(f"  [{exp_count}/{total_experiments}] Seed {seed} (ETA: {eta/60:.1f}min)...", 
                          end=' ', flush=True)
                    
                    result = run_single_experiment(
                        model_type=model_type,
                        method=method,
                        train_data={
                            'dataset': datasets_dict[dataset_name]['train'],
                            'classes': datasets_dict[dataset_name]['train_classes'],
                        },
                        test_data={
                            'dataset': datasets_dict[dataset_name]['test'],
                            'classes': datasets_dict[dataset_name]['test_classes'],
                        },
                        retention_data={
                            'dataset': datasets_dict['mini_imagenet']['test'],
                            'classes': datasets_dict['mini_imagenet']['test_classes'],
                        },
                        config=config,
                        seed=seed,
                    )
                    
                    if result:
                        all_results[model_type][dataset_name][method].append(result)
                        print(f"Task={result['task_acc']:.1f}%, Retention={result['retention_acc']:.1f}%")
                    else:
                        print("Skipped")
    
    # Aggregate results
    final_results = {
        'config': config,
        'baselines': baselines,
        'experiments': {},
    }
    
    for model_type in model_types:
        final_results['experiments'][model_type] = {}
        for dataset_name in train_datasets:
            final_results['experiments'][model_type][dataset_name] = {}
            for method in methods:
                if model_type == 'resnet' and method == 'lora':
                    continue
                
                results_list = all_results[model_type][dataset_name][method]
                if not results_list:
                    continue
                
                task_accs = [r['task_acc'] for r in results_list]
                ret_accs = [r['retention_acc'] for r in results_list]
                n_params = results_list[0]['n_params']
                
                baseline = baselines[model_type]
                
                final_results['experiments'][model_type][dataset_name][method] = {
                    'task_acc_mean': np.mean(task_accs),
                    'task_acc_std': np.std(task_accs),
                    'retention_acc_mean': np.mean(ret_accs),
                    'retention_acc_std': np.std(ret_accs),
                    'retention_pct': 100 * np.mean(ret_accs) / baseline,
                    'forgetting': baseline - np.mean(ret_accs),
                    'n_params': n_params,
                }
    
    return final_results


def print_results_table(results):
    """Print formatted results table"""
    baselines = results['baselines']
    experiments = results['experiments']
    
    print("\n" + "="*100)
    print("FINAL RESULTS")
    print("="*100)
    
    for model_type in ['vit', 'resnet']:
        print(f"\n{'='*80}")
        print(f"  {model_type.upper()} (Baseline Mini-ImageNet: {baselines[model_type]:.1f}%)")
        print(f"{'='*80}")
        
        if model_type not in experiments:
            continue
        
        for dataset_name in ['cub', 'flowers', 'aircraft']:
            if dataset_name not in experiments[model_type]:
                continue
            
            print(f"\n  Dataset: {dataset_name.upper()}")
            print(f"  {'Method':<12} | {'Params':>10} | {'Task Acc':>14} | {'Retention':>14} | {'Retained%':>10} | {'Forgot':>8}")
            print(f"  {'-'*12}-+-{'-'*10}-+-{'-'*14}-+-{'-'*14}-+-{'-'*10}-+-{'-'*8}")
            
            methods = ['baseline', 'adapters', 'lora', 'bitfit', 'finetune']
            for method in methods:
                if method not in experiments[model_type][dataset_name]:
                    continue
                
                r = experiments[model_type][dataset_name][method]
                print(f"  {method:<12} | {r['n_params']:>10,} | "
                      f"{r['task_acc_mean']:>5.1f} ± {r['task_acc_std']:>4.1f}% | "
                      f"{r['retention_acc_mean']:>5.1f} ± {r['retention_acc_std']:>4.1f}% | "
                      f"{r['retention_pct']:>8.1f}% | "
                      f"{r['forgetting']:>6.1f}%")


def generate_latex_tables(results):
    """Generate LaTeX tables for paper"""
    baselines = results['baselines']
    experiments = results['experiments']
    
    latex = []
    latex.append("% Auto-generated LaTeX tables")
    latex.append("")
    
    for model_type in ['vit', 'resnet']:
        if model_type not in experiments:
            continue
        
        model_name = "ViT-Small/16" if model_type == 'vit' else "ResNet-50"
        
        latex.append(f"% {model_name} Results")
        latex.append("\\begin{table}[t]")
        latex.append("\\centering")
        latex.append("\\caption{" + f"{model_name} few-shot learning with catastrophic forgetting evaluation. "
                    f"Baseline Mini-ImageNet: {baselines[model_type]:.1f}\\%." + "}")
        latex.append("\\label{tab:" + model_type + "_results}")
        latex.append("\\begin{tabular}{llccccc}")
        latex.append("\\toprule")
        latex.append("Dataset & Method & Params & Task Acc & Retention & Retained\\% \\\\")
        latex.append("\\midrule")
        
        for i, dataset_name in enumerate(['cub', 'flowers', 'aircraft']):
            if dataset_name not in experiments[model_type]:
                continue
            
            dataset_display = {'cub': 'CUB-200', 'flowers': 'Flowers-102', 'aircraft': 'Aircraft'}[dataset_name]
            
            methods = ['baseline', 'adapters', 'lora', 'bitfit', 'finetune']
            for j, method in enumerate(methods):
                if method not in experiments[model_type][dataset_name]:
                    continue
                
                r = experiments[model_type][dataset_name][method]
                
                ds_col = dataset_display if j == 0 else ""
                if j == 0:
                    ds_col = f"\\multirow{{5}}{{*}}{{{dataset_display}}}"
                
                param_str = f"{r['n_params']:,}" if r['n_params'] > 0 else "0"
                
                latex.append(f"{ds_col} & {method.capitalize()} & {param_str} & "
                           f"${r['task_acc_mean']:.1f} \\pm {r['task_acc_std']:.1f}$ & "
                           f"${r['retention_acc_mean']:.1f} \\pm {r['retention_acc_std']:.1f}$ & "
                           f"{r['retention_pct']:.1f}\\% \\\\")
            
            if i < 2:
                latex.append("\\midrule")
        
        latex.append("\\bottomrule")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")
        latex.append("")
    
    return "\n".join(latex)


def save_results(results, output_dir='results'):
    """Save results to files"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save JSON
    json_path = os.path.join(output_dir, f'comprehensive_results_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON results saved to: {json_path}")
    
    # Save LaTeX tables
    latex_path = os.path.join(output_dir, f'latex_tables_{timestamp}.tex')
    latex = generate_latex_tables(results)
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"LaTeX tables saved to: {latex_path}")
    
    # Save human-readable summary
    summary_path = os.path.join(output_dir, f'summary_{timestamp}.txt')
    with open(summary_path, 'w') as f:
        import sys
        old_stdout = sys.stdout
        sys.stdout = f
        print_results_table(results)
        sys.stdout = old_stdout
    print(f"Summary saved to: {summary_path}")
    
    return json_path, latex_path, summary_path


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run comprehensive experiments')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    parser.add_argument('--train-episodes', type=int, default=1500)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--quick', action='store_true', help='Quick run with fewer episodes')
    args = parser.parse_args()
    
    config = CONFIG.copy()
    config['seeds'] = args.seeds
    config['train_episodes'] = args.train_episodes
    config['eval_episodes'] = args.eval_episodes
    
    if args.quick:
        config['train_episodes'] = 500
        config['eval_episodes'] = 100
    
    # Run experiments
    results = run_all_experiments(config)
    
    # Print results
    print_results_table(results)
    
    # Save results
    save_results(results)
    
    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETE!")
    print("="*80)
