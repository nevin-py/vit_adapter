#!/usr/bin/env python3
"""
Download and setup CUB-200-2011 dataset for few-shot learning.

CUB-200 is a fine-grained bird classification dataset with 200 species.
It's harder than Mini-ImageNet because:
1. All classes are birds - requires learning subtle differences
2. High intra-class variance (different poses, backgrounds)
3. Low inter-class variance (birds look similar)

Standard few-shot split:
- Train: 100 classes
- Val: 50 classes  
- Test: 50 classes
"""

import os
import sys
import tarfile
import shutil
from pathlib import Path
import urllib.request
import random

def download_file(url: str, dest: str, desc: str = "Downloading"):
    """Download file with progress bar."""
    print(f"{desc}: {url}")
    
    def progress_hook(count, block_size, total_size):
        percent = min(100, count * block_size * 100 // total_size)
        mb_done = count * block_size / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  {percent}% ({mb_done:.1f}/{mb_total:.1f} MB)")
        sys.stdout.flush()
    
    urllib.request.urlretrieve(url, dest, progress_hook)
    print()


def setup_cub_fewshot(data_root: str, seed: int = 42):
    """
    Download CUB-200 and organize for few-shot learning.
    
    Split: 100 train / 50 val / 50 test classes
    """
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    
    # CUB download URL
    cub_url = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
    tgz_path = data_root / "CUB_200_2011.tgz"
    
    # Check if already set up
    if (data_root / "train").exists() and (data_root / "test").exists():
        print("CUB-200 already set up!")
        return verify_setup(data_root)
    
    # Download if needed
    if not tgz_path.exists():
        print("Downloading CUB-200-2011 dataset (~1.1GB)...")
        download_file(cub_url, str(tgz_path), "Downloading CUB-200")
    
    # Extract
    extract_dir = data_root / "CUB_200_2011"
    if not extract_dir.exists():
        print("Extracting dataset...")
        with tarfile.open(tgz_path, 'r:gz') as tar:
            tar.extractall(data_root)
    
    # The images are in CUB_200_2011/images/
    images_dir = extract_dir / "images"
    
    if not images_dir.exists():
        print(f"Error: Expected images at {images_dir}")
        return False
    
    # Get all class folders (001.Black_footed_Albatross, etc.)
    class_folders = sorted([d for d in images_dir.iterdir() if d.is_dir()])
    print(f"Found {len(class_folders)} bird species")
    
    # Create few-shot splits (100/50/50)
    random.seed(seed)
    class_names = [c.name for c in class_folders]
    random.shuffle(class_names)
    
    train_classes = class_names[:100]
    val_classes = class_names[100:150]
    test_classes = class_names[150:200]
    
    print(f"\nCreating few-shot splits:")
    print(f"  Train: {len(train_classes)} classes")
    print(f"  Val: {len(val_classes)} classes")
    print(f"  Test: {len(test_classes)} classes")
    
    # Create split directories
    for split, classes in [("train", train_classes), ("val", val_classes), ("test", test_classes)]:
        split_dir = data_root / split
        split_dir.mkdir(exist_ok=True)
        
        for class_name in classes:
            src = images_dir / class_name
            dst = split_dir / class_name
            
            if not dst.exists():
                # Copy the class folder
                shutil.copytree(src, dst)
        
        # Count images
        n_images = sum(len(list((split_dir / c).glob("*.jpg"))) for c in classes)
        print(f"  {split}: {n_images} images")
    
    print("\nCUB-200 setup complete!")
    return verify_setup(data_root)


def verify_setup(data_root: Path):
    """Verify the dataset is properly set up."""
    data_root = Path(data_root)
    
    print("\n=== CUB-200 Verification ===")
    
    for split in ["train", "val", "test"]:
        split_dir = data_root / split
        if not split_dir.exists():
            print(f"❌ Missing {split} directory")
            return False
        
        classes = [d for d in split_dir.iterdir() if d.is_dir()]
        n_images = sum(len(list(c.glob("*.jpg"))) for c in classes)
        print(f"{split}: {len(classes)} classes, {n_images} images")
    
    # Check no class overlap
    train_classes = set(d.name for d in (data_root / "train").iterdir() if d.is_dir())
    val_classes = set(d.name for d in (data_root / "val").iterdir() if d.is_dir())
    test_classes = set(d.name for d in (data_root / "test").iterdir() if d.is_dir())
    
    if train_classes & val_classes or train_classes & test_classes or val_classes & test_classes:
        print("❌ Class overlap detected!")
        return False
    
    print("✓ No class overlap between splits")
    print("✓ CUB-200 ready for few-shot learning!")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download CUB-200 for few-shot learning")
    parser.add_argument("--data_root", type=str, default="./data/cub_200",
                        help="Root directory for CUB-200 data")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for class splits")
    parser.add_argument("--verify", action="store_true",
                        help="Only verify existing setup")
    
    args = parser.parse_args()
    
    if args.verify:
        verify_setup(Path(args.data_root))
    else:
        setup_cub_fewshot(args.data_root, args.seed)
