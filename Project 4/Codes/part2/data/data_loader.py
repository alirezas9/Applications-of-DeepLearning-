"""
Downloads CIFAR-10 (if not already present) into `data/dataset` and builds
train / validation / test PyTorch DataLoaders.

Note: only torchvision's dataset utilities are used here to download and
decode the raw CIFAR-10 files. The model and the attention mechanism
(models/model.py) are implemented from scratch, per the assignment's
"no ready-made library/code" requirement.
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(cfg, train: bool):
    data_cfg = cfg["data"]
    image_size = data_cfg.get("image_size", 32)
    mean = data_cfg.get("normalize_mean", [0.4914, 0.4822, 0.4465])
    std = data_cfg.get("normalize_std", [0.2470, 0.2435, 0.2616])

    ops = []

    # Only resize if a non-native size is requested (used later for the
    # "input image enlarged to 64x64" experiment in section 2.2-a).
    if image_size != 32:
        ops.append(transforms.Resize((image_size, image_size)))

    if train and data_cfg.get("augment", True):
        ops.append(transforms.RandomCrop(image_size, padding=4))
        ops.append(transforms.RandomHorizontalFlip())

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(ops)


def get_dataloaders(cfg):
    """
    Builds train / val / test dataloaders for CIFAR-10.

    Train and validation come from CIFAR-10's 50k-image train split (split
    according to `data.val_split`); test uses CIFAR-10's official 10k-image
    test split. Validation/test never receive the training-time augmentations.

    Returns
    -------
    train_loader, val_loader, test_loader, classes
    """
    data_cfg = cfg["data"]
    data_dir = data_cfg.get("data_dir", "./data/dataset")
    os.makedirs(data_dir, exist_ok=True)

    set_seed(cfg.get("seed", 42))

    train_transform = build_transforms(cfg, train=True)
    eval_transform = build_transforms(cfg, train=False)

    # Downloads automatically the first time it is run (needs internet
    # access); reuses the cached files afterwards.
    full_train_set = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    # torchvision Dataset objects apply a single transform to every sample,
    # so a second view of the same files (with eval-time transform) is
    # needed for the validation split. No data is re-downloaded.
    full_train_set_eval = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=eval_transform
    )

    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    val_split = data_cfg.get("val_split", 0.1)
    n_total = len(full_train_set)
    n_val = int(n_total * val_split)

    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    perm = torch.randperm(n_total, generator=generator).tolist()
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    train_set = Subset(full_train_set, train_indices)
    val_set = Subset(full_train_set_eval, val_indices)

    batch_size = data_cfg.get("batch_size", 128)
    num_workers = data_cfg.get("num_workers", 2)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    classes = full_train_set.classes
    return train_loader, val_loader, test_loader, classes


if __name__ == "__main__":
    # Quick manual check: `python data/data_loader.py` (run from project root)
    import yaml

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    train_loader, val_loader, test_loader, classes = get_dataloaders(cfg)
    print(f"classes: {classes}")
    print(
        f"train batches: {len(train_loader)}  "
        f"val batches: {len(val_loader)}  "
        f"test batches: {len(test_loader)}"
    )
    x, y = next(iter(train_loader))
    print(f"batch shape: {x.shape}, labels shape: {y.shape}")
