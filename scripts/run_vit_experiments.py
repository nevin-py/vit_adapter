"""
Streamlined Comprehensive Experiments
=====================================
Quick but thorough comparison for publication.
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
from collections import defaultdict
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# ADAPTERS AND MODELS
# =============================================================================

class BottleneckAdapter(nn.Module):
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
    def __init__(self, in_dim, out_dim, rank=8):
        super().__init__()
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        return self.lora_B(self.lora_A(x))


def create_vit_model(method='baseline'):
    """Create ViT model with specified adaptation method"""
    vit = timm.create_model('vit_small_patch16_224', pretrained=True)
    vit.head = nn.Identity()
    
    # Freeze all by default
    for p in vit.parameters():
        p.requires_grad = False
    
    adapters = None
    lora_layers = None
    
    if method == 'baseline':
        pass  # All frozen
    
    elif method == 'adapters':
        adapters = nn.ModuleList([BottleneckAdapter(384, 64) for _ in range(12)])
    
    elif method == 'lora':
        lora_layers = nn.ModuleList([LoRALayer(384, 384*3, rank=8) for _ in range(12)])
    
    elif method == 'bitfit':
        for name, p in vit.named_parameters():
            if 'bias' in name:
                p.requires_grad = True
    
    elif method == 'finetune':
        for i in range(8, 12):
            for p in vit.blocks[i].parameters():
                p.requires_grad = True
        for p in vit.norm.parameters():
            p.requires_grad = True
    
    return vit, adapters, lora_layers, method


def forward_vit(vit, adapters, lora_layers, method, x):
    """Forward pass through ViT with adaptation"""
    if method in ['baseline', 'bitfit', 'finetune']:
        return vit.forward_features(x)[:, 0]
    
    elif method == 'adapters':
        x = vit.patch_embed(x)
        x = vit._pos_embed(x)
        x = vit.patch_drop(x)
        x = vit.norm_pre(x)
        for i, block in enumerate(vit.blocks):
            x = block(x)
            x = adapters[i](x)
        x = vit.norm(x)
        return x[:, 0]
    
    elif method == 'lora':
        x = vit.patch_embed(x)
        x = vit._pos_embed(x)
        x = vit.patch_drop(x)
        x = vit.norm_pre(x)
        for i, block in enumerate(vit.blocks):
            B, N, C = x.shape
            qkv = block.attn.qkv(x) + lora_layers[i](x)
            qkv = qkv.reshape(B, N, 3, block.attn.num_heads, C // block.attn.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * block.attn.scale
            attn = attn.softmax(dim=-1)
            x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x_attn = block.attn.proj(x_attn)
            x = x + block.drop_path1(block.ls1(x_attn))
            x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
        x = vit.norm(x)
        return x[:, 0]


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


# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================

def train_model(vit, adapters, lora_layers, method, train_dataset, train_classes, n_episodes=1000, lr=1e-3):
    """Train model with episodic learning"""
    params = []
    if method == 'adapters' and adapters:
        params = list(adapters.parameters())
    elif method == 'lora' and lora_layers:
        params = list(lora_layers.parameters())
    elif method in ['bitfit', 'finetune']:
        params = [p for p in vit.parameters() if p.requires_grad]
    
    if not params:
        return  # Nothing to train
    
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scaler = GradScaler('cuda')
    
    vit.train()
    if adapters:
        adapters.train()
    if lora_layers:
        lora_layers.train()
    
    for ep in range(n_episodes):
        s, q, l = sample_episode(train_dataset, train_classes, 5, 1, 10)
        s, q, l = s.to(device), q.to(device), l.to(device)
        
        optimizer.zero_grad()
        with autocast('cuda'):
            sf = forward_vit(vit, adapters, lora_layers, method, s)
            qf = forward_vit(vit, adapters, lora_layers, method, q)
            proto = sf.view(5, 1, -1).mean(1)
            logits = -torch.cdist(qf, proto) / 10.0
            loss = F.cross_entropy(logits, l)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def evaluate(vit, adapters, lora_layers, method, dataset, class_imgs, n_episodes=100):
    """Evaluate few-shot accuracy"""
    vit.eval()
    if adapters:
        adapters.eval()
    if lora_layers:
        lora_layers.eval()
    
    correct, total = 0, 0
    
    with torch.no_grad():
        for _ in range(n_episodes):
            s, q, l = sample_episode(dataset, class_imgs, 5, 1, 15)
            s, q, l = s.to(device), q.to(device), l.to(device)
            
            with autocast('cuda'):
                sf = forward_vit(vit, adapters, lora_layers, method, s)
                qf = forward_vit(vit, adapters, lora_layers, method, q)
                proto = sf.view(5, 1, -1).mean(1)
                pred = torch.cdist(qf, proto).argmin(1)
                correct += (pred == l).sum().item()
                total += l.size(0)
    
    return 100 * correct / total


def run_single_experiment(method, train_ds, train_cls, test_ds, test_cls, 
                          mini_test, mini_cls, seed=42, n_episodes=1000):
    """Run one experiment configuration"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    vit, adapters, lora_layers, _ = create_vit_model(method)
    vit = vit.to(device)
    if adapters:
        adapters = adapters.to(device)
    if lora_layers:
        lora_layers = lora_layers.to(device)
    
    # Count params
    n_params = 0
    if method == 'adapters' and adapters:
        n_params = sum(p.numel() for p in adapters.parameters())
    elif method == 'lora' and lora_layers:
        n_params = sum(p.numel() for p in lora_layers.parameters())
    elif method in ['bitfit', 'finetune']:
        n_params = sum(p.numel() for p in vit.parameters() if p.requires_grad)
    
    # Train
    train_model(vit, adapters, lora_layers, method, train_ds, train_cls, n_episodes)
    
    # Evaluate
    task_acc = evaluate(vit, adapters, lora_layers, method, test_ds, test_cls)
    retention_acc = evaluate(vit, adapters, lora_layers, method, mini_test, mini_cls)
    
    del vit, adapters, lora_layers
    torch.cuda.empty_cache()
    
    return task_acc, retention_acc, n_params


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--episodes', type=int, default=1000)
    args = parser.parse_args()
    
    transform, train_aug = get_transforms()
    
    print("Loading datasets...")
    
    # Mini-ImageNet (retention test)
    mini_test = datasets.ImageFolder('data/mini_imagenet/test', transform=transform)
    mini_classes = group_by_class(mini_test)
    
    # CUB-200
    cub_train = datasets.ImageFolder('data/cub_200/train', transform=train_aug)
    cub_test = datasets.ImageFolder('data/cub_200/test', transform=transform)
    cub_train_cls = group_by_class(cub_train)
    cub_test_cls = group_by_class(cub_test)
    
    # Flowers-102
    flowers_train = datasets.ImageFolder('data/flowers102/train', transform=train_aug)
    flowers_test = datasets.ImageFolder('data/flowers102/test', transform=transform)
    flowers_train_cls = group_by_class(flowers_train)
    flowers_test_cls = group_by_class(flowers_test)
    
    # Aircraft
    aircraft_train = datasets.ImageFolder('data/fgvc_aircraft/train', transform=train_aug)
    aircraft_test = datasets.ImageFolder('data/fgvc_aircraft/test', transform=transform)
    aircraft_train_cls = group_by_class(aircraft_train)
    aircraft_test_cls = group_by_class(aircraft_test)
    
    print(f"Mini-ImageNet: {len(mini_classes)} classes")
    print(f"CUB: {len(cub_train_cls)} train, {len(cub_test_cls)} test classes")
    print(f"Flowers: {len(flowers_train_cls)} train, {len(flowers_test_cls)} test classes")
    print(f"Aircraft: {len(aircraft_train_cls)} train, {len(aircraft_test_cls)} test classes")
    
    # Get baseline accuracy
    print("\nComputing baseline Mini-IN accuracy...")
    vit, _, _, _ = create_vit_model('baseline')
    vit = vit.to(device)
    baseline_acc = evaluate(vit, None, None, 'baseline', mini_test, mini_classes)
    print(f"Baseline Mini-IN: {baseline_acc:.1f}%")
    del vit
    torch.cuda.empty_cache()
    
    # Datasets and methods
    datasets_cfg = {
        'CUB': (cub_train, cub_train_cls, cub_test, cub_test_cls),
        'Flowers': (flowers_train, flowers_train_cls, flowers_test, flowers_test_cls),
        'Aircraft': (aircraft_train, aircraft_train_cls, aircraft_test, aircraft_test_cls),
    }
    methods = ['baseline', 'adapters', 'lora', 'bitfit', 'finetune']
    
    results = {}
    
    for ds_name, (train_ds, train_cls, test_ds, test_cls) in datasets_cfg.items():
        print(f"\n{'='*60}")
        print(f"  Dataset: {ds_name}")
        print(f"{'='*60}")
        
        results[ds_name] = {}
        
        for method in methods:
            print(f"\n  Method: {method.upper()}")
            
            task_accs, ret_accs = [], []
            n_params = 0
            
            for seed in args.seeds:
                print(f"    Seed {seed}...", end=' ', flush=True)
                task, ret, n_params = run_single_experiment(
                    method, train_ds, train_cls, test_ds, test_cls,
                    mini_test, mini_classes, seed=seed, n_episodes=args.episodes
                )
                task_accs.append(task)
                ret_accs.append(ret)
                print(f"Task={task:.1f}%, Retention={ret:.1f}%")
            
            task_m, task_s = np.mean(task_accs), np.std(task_accs)
            ret_m, ret_s = np.mean(ret_accs), np.std(ret_accs)
            retained_pct = 100 * ret_m / baseline_acc
            
            results[ds_name][method] = {
                'task': (task_m, task_s),
                'retention': (ret_m, ret_s),
                'retained_pct': retained_pct,
                'params': n_params
            }
            
            print(f"    => Task: {task_m:.1f}±{task_s:.1f}%, Retention: {ret_m:.1f}±{ret_s:.1f}% ({retained_pct:.1f}% retained)")
    
    # Print summary table
    print("\n" + "="*80)
    print("FINAL RESULTS - ViT-Small/16 on 3 Datasets")
    print("="*80)
    print(f"Baseline Mini-ImageNet accuracy: {baseline_acc:.1f}%")
    print()
    
    for ds_name in datasets_cfg.keys():
        print(f"\n{ds_name}:")
        print(f"{'Method':<12} | {'Params':>10} | {'Task Acc':>14} | {'Mini-IN Ret':>14} | {'Retained%':>10}")
        print(f"{'-'*12}-+-{'-'*10}-+-{'-'*14}-+-{'-'*14}-+-{'-'*10}")
        
        for method in methods:
            r = results[ds_name][method]
            task_m, task_s = r['task']
            ret_m, ret_s = r['retention']
            print(f"{method:<12} | {r['params']:>10,} | {task_m:>5.1f} ± {task_s:>4.1f}% | {ret_m:>5.1f} ± {ret_s:>4.1f}% | {r['retained_pct']:>8.1f}%")
    
    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/vit_comprehensive.json', 'w') as f:
        json.dump({
            'baseline_acc': baseline_acc,
            'results': {ds: {m: {
                'task_mean': results[ds][m]['task'][0],
                'task_std': results[ds][m]['task'][1],
                'retention_mean': results[ds][m]['retention'][0],
                'retention_std': results[ds][m]['retention'][1],
                'retained_pct': results[ds][m]['retained_pct'],
                'params': results[ds][m]['params']
            } for m in methods} for ds in datasets_cfg.keys()}
        }, f, indent=2)
    
    print(f"\nResults saved to results/vit_comprehensive.json")


if __name__ == '__main__':
    main()
