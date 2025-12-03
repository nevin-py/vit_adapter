#!/usr/bin/env python3
"""
Script to set up Mini-ImageNet dataset from various sources.
Creates proper train/val/test splits.
"""

import os
import shutil
from pathlib import Path
import random

# Standard Mini-ImageNet splits (from Vinyals et al. / Ravi & Larochelle)
# 64 train, 16 val, 20 test classes

TRAIN_CLASSES = [
    'n01532829', 'n01558993', 'n01704323', 'n01749939', 'n01770081',
    'n01843383', 'n01910747', 'n02074367', 'n02089867', 'n02091831',
    'n02101006', 'n02105505', 'n02108089', 'n02108551', 'n02108915',
    'n02111277', 'n02113712', 'n02120079', 'n02165456', 'n02457408',
    'n02606052', 'n02687172', 'n02747177', 'n02795169', 'n02823428',
    'n02966193', 'n03017168', 'n03047690', 'n03062245', 'n03207743',
    'n03220513', 'n03337140', 'n03347037', 'n03400231', 'n03476684',
    'n03527444', 'n03676483', 'n03838899', 'n03854065', 'n03888605',
    'n03908618', 'n03924679', 'n03998194', 'n04067472', 'n04243546',
    'n04251144', 'n04258138', 'n04275548', 'n04296562', 'n04389033',
    'n04435653', 'n04443257', 'n04509417', 'n04515003', 'n04596742',
    'n04604644', 'n04612504', 'n06794110', 'n07584110', 'n07697537',
    'n07747607', 'n09246464', 'n13054560', 'n13133613'
]

VAL_CLASSES = [
    'n01855672', 'n02110063', 'n02110341', 'n02116738', 'n02129165',
    'n02138441', 'n02174001', 'n02219486', 'n02443484', 'n02871525',
    'n03127925', 'n03146219', 'n03272010', 'n03544143', 'n03775546',
    'n04146614'
]

TEST_CLASSES = [
    'n01930112', 'n01981276', 'n02099601', 'n02105855', 'n02114548',
    'n02121808', 'n02129604', 'n02138441', 'n02443484', 'n02950826',
    'n03017168', 'n03075370', 'n03146219', 'n03417042', 'n03476684',
    'n03544143', 'n03838899', 'n04149813', 'n04418357', 'n04522168'
]


def organize_mini_imagenet(source_dir: str, target_dir: str):
    """
    Organize Mini-ImageNet from flat structure to train/val/test splits.
    
    If we only have 64 classes (train classes), we'll create a synthetic
    split for experimentation.
    """
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    
    # Get available classes
    available_classes = sorted([d.name for d in source_dir.iterdir() if d.is_dir()])
    print(f"Found {len(available_classes)} classes in source directory")
    
    # Check if we have all 100 classes or just training classes
    if len(available_classes) >= 100:
        # Full dataset - use standard splits
        train_classes = TRAIN_CLASSES
        val_classes = VAL_CLASSES
        test_classes = TEST_CLASSES
    else:
        # Only have subset - create our own split
        print("Only subset available - creating custom train/val/test split")
        random.seed(42)
        random.shuffle(available_classes)
        
        n_classes = len(available_classes)
        n_train = int(n_classes * 0.64)  # ~64%
        n_val = int(n_classes * 0.16)    # ~16%
        
        train_classes = available_classes[:n_train]
        val_classes = available_classes[n_train:n_train + n_val]
        test_classes = available_classes[n_train + n_val:]
        
        print(f"Split: {len(train_classes)} train, {len(val_classes)} val, {len(test_classes)} test")
    
    # Create directories
    for split, classes in [('train', train_classes), ('val', val_classes), ('test', test_classes)]:
        split_dir = target_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        
        copied = 0
        for cls in classes:
            src_cls_dir = source_dir / cls
            if src_cls_dir.exists():
                dst_cls_dir = split_dir / cls
                if not dst_cls_dir.exists():
                    shutil.copytree(src_cls_dir, dst_cls_dir)
                    copied += 1
        
        print(f"{split}: {copied} classes copied")
    
    print(f"\nDataset organized in {target_dir}")


def count_images(data_dir: str):
    """Count images in each split."""
    data_dir = Path(data_dir)
    
    for split in ['train', 'val', 'test']:
        split_dir = data_dir / split
        if split_dir.exists():
            classes = list(split_dir.iterdir())
            n_classes = len(classes)
            n_images = sum(
                len(list(c.glob('*.jpg')) + list(c.glob('*.JPEG')) + list(c.glob('*.png')))
                for c in classes if c.is_dir()
            )
            print(f"{split}: {n_classes} classes, {n_images} images")
        else:
            print(f"{split}: not found")


if __name__ == "__main__":
    import sys
    
    source = sys.argv[1] if len(sys.argv) > 1 else "./data/miniImagenet3"
    target = sys.argv[2] if len(sys.argv) > 2 else "./data/mini_imagenet"
    
    print(f"Source: {source}")
    print(f"Target: {target}")
    print()
    
    organize_mini_imagenet(source, target)
    print()
    count_images(target)
