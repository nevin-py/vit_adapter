#!/usr/bin/env python3
"""
Script to download and prepare Mini-ImageNet dataset.

Mini-ImageNet is a subset of ImageNet with 100 classes, each having 600 images.
Split: 64 train, 16 val, 20 test classes.
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
import urllib.request
import zipfile
import tarfile
import pickle
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""
    
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url: str, output_path: str, desc: str = None):
    """Download a file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def create_mini_imagenet_splits(data_root: str):
    """
    Create train/val/test split files for Mini-ImageNet.
    
    This creates placeholder files. Users need to download the actual dataset
    from one of these sources:
    
    1. Ravi & Larochelle version: https://github.com/twitter/meta-learning-lstm
    2. Vinyals version: https://github.com/deepmind/learning-to-learn
    3. Ren et al. version: https://github.com/renmengye/few-shot-ssl-public
    
    The dataset consists of:
    - 64 training classes
    - 16 validation classes  
    - 20 test classes
    - 600 images per class (84x84 pixels typically)
    """
    
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    
    print("Mini-ImageNet Dataset Setup")
    print("="*60)
    print("\nMini-ImageNet needs to be downloaded manually due to licensing.")
    print("\nRecommended sources:")
    print("1. https://drive.google.com/file/d/1fJAK5WZTjerW7EWHHQAR9pRJVNg1T1Y7/view")
    print("   (mini-imagenet.zip from Ren et al.)")
    print("\n2. https://github.com/yaoyao-liu/mini-imagenet-tools")
    print("   (Tools to create Mini-ImageNet from full ImageNet)")
    print("\n3. https://www.kaggle.com/datasets/arjunashok33/miniimagenet")
    print("   (Pre-processed Mini-ImageNet)")
    
    print(f"\nExpected directory structure in {data_root}:")
    print("""
    mini_imagenet/
    ├── train/
    │   ├── n01532829/
    │   │   ├── n0153282900000001.jpg
    │   │   └── ...
    │   └── ... (64 class folders)
    ├── val/
    │   └── ... (16 class folders)
    └── test/
        └── ... (20 class folders)
    
    OR pickle format:
    
    mini_imagenet/
    ├── train.pkl
    ├── val.pkl
    └── test.pkl
    """)
    
    # Create directory structure
    for split in ['train', 'val', 'test']:
        split_dir = data_root / split
        split_dir.mkdir(exist_ok=True)
    
    print(f"\nCreated directories in {data_root}")
    print("\nOnce you have the dataset, place it in the structure shown above.")
    
    return data_root


def verify_dataset(data_root: str) -> bool:
    """Verify that Mini-ImageNet dataset is properly set up."""
    data_root = Path(data_root)
    
    # Check for pickle format
    pkl_files = ['train.pkl', 'val.pkl', 'test.pkl']
    if all((data_root / f).exists() for f in pkl_files):
        print("✓ Found pickle format dataset")
        
        # Verify contents
        for split in ['train', 'val', 'test']:
            with open(data_root / f'{split}.pkl', 'rb') as f:
                data = pickle.load(f, encoding='latin1')
            
            if isinstance(data, dict):
                if 'image_data' in data:
                    n_images = len(data['image_data'])
                    n_classes = len(data.get('class_dict', {}))
                elif 'data' in data:
                    n_images = len(data['data'])
                    n_classes = len(set(data.get('labels', [])))
                else:
                    print(f"✗ Unknown pickle format for {split}.pkl")
                    continue
                    
                print(f"  {split}: {n_images} images, {n_classes} classes")
        
        return True
    
    # Check for folder format
    splits = ['train', 'val', 'test']
    expected_classes = {'train': 64, 'val': 16, 'test': 20}
    
    all_valid = True
    for split in splits:
        split_dir = data_root / split
        if not split_dir.exists():
            print(f"✗ Missing {split} directory")
            all_valid = False
            continue
        
        class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        n_classes = len(class_dirs)
        
        if n_classes == 0:
            print(f"✗ No class directories in {split}")
            all_valid = False
        elif n_classes != expected_classes[split]:
            print(f"⚠ {split} has {n_classes} classes (expected {expected_classes[split]})")
        else:
            print(f"✓ {split}: {n_classes} classes")
            
            # Count images
            total_images = sum(
                len(list(d.glob('*.jpg')) + list(d.glob('*.JPEG')))
                for d in class_dirs
            )
            print(f"  Total images: {total_images}")
    
    return all_valid


def convert_to_pickle(data_root: str, output_root: str = None):
    """
    Convert folder-based Mini-ImageNet to pickle format.
    
    This is useful for faster loading.
    """
    import numpy as np
    from PIL import Image
    
    data_root = Path(data_root)
    output_root = Path(output_root) if output_root else data_root
    output_root.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        split_dir = data_root / split
        if not split_dir.exists():
            print(f"Skipping {split} - directory not found")
            continue
        
        print(f"\nProcessing {split}...")
        
        images = []
        labels = []
        class_dict = {}
        
        class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        
        for class_idx, class_dir in enumerate(tqdm(class_dirs, desc=f"Loading {split}")):
            class_name = class_dir.name
            class_dict[class_name] = []
            
            for img_path in sorted(class_dir.glob('*.jpg')) + sorted(class_dir.glob('*.JPEG')):
                img = Image.open(img_path).convert('RGB')
                img = img.resize((84, 84))  # Standard Mini-ImageNet size
                img_array = np.array(img)
                
                images.append(img_array)
                labels.append(class_idx)
                class_dict[class_name].append(len(images) - 1)
        
        # Save pickle
        data = {
            'image_data': np.array(images),
            'class_dict': class_dict
        }
        
        output_path = output_root / f'{split}.pkl'
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Saved {output_path}: {len(images)} images, {len(class_dict)} classes")


def main():
    parser = argparse.ArgumentParser(description="Mini-ImageNet dataset preparation")
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data/mini_imagenet",
        help="Root directory for dataset"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing dataset"
    )
    parser.add_argument(
        "--convert_to_pickle",
        action="store_true",
        help="Convert folder format to pickle"
    )
    
    args = parser.parse_args()
    
    if args.verify:
        print("Verifying Mini-ImageNet dataset...")
        valid = verify_dataset(args.data_root)
        if valid:
            print("\n✓ Dataset verification passed!")
        else:
            print("\n✗ Dataset verification failed. Please check the setup.")
    elif args.convert_to_pickle:
        print("Converting to pickle format...")
        convert_to_pickle(args.data_root)
    else:
        create_mini_imagenet_splits(args.data_root)


if __name__ == "__main__":
    main()
