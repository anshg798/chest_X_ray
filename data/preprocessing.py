"""
Image Preprocessing & Augmentation
====================================
Provides train / validation / test transform pipelines for chest X-rays.

Augmentation strategy is conservative: chest X-rays must not be flipped
vertically (that would put the heart on the wrong side) and extreme colour
jitter doesn't apply to greyscale-converted X-rays.
"""

from __future__ import annotations

from typing import List

import torchvision.transforms as T


def get_transforms(
    split: str = "train",
    image_size: int = 224,
    mean: List[float] = (0.485, 0.456, 0.406),
    std: List[float] = (0.229, 0.224, 0.225),
) -> T.Compose:
    """
    Return a torchvision Compose pipeline for the given data split.

    Args:
        split:       ``"train"`` | ``"val"`` | ``"test"``
        image_size:  Target square size (224 for DenseNet, 224 for ViT).
        mean / std:  Normalisation statistics.
                     ImageNet = (0.485,0.456,0.406) / (0.229,0.224,0.225)
                     ViT      = (0.5, 0.5, 0.5)    / (0.5, 0.5, 0.5)
    """
    normalize = T.Normalize(mean=mean, std=std)

    if split == "train":
        return T.Compose([
            T.Resize((image_size + 32, image_size + 32)),   # slight over-size
            T.RandomCrop(image_size),
            T.RandomHorizontalFlip(p=0.5),                  # LR flip is valid
            T.RandomRotation(degrees=10),                   # small rotation
            T.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.0, hue=0.0,                    # no hue/sat for X-ray
            ),
            T.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                shear=5,
            ),
            T.ToTensor(),
            normalize,
        ])
    else:  # val / test — deterministic
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            normalize,
        ])


def get_gradcam_transforms(
    image_size: int = 224,
    mean: List[float] = (0.485, 0.456, 0.406),
    std: List[float] = (0.229, 0.224, 0.225),
) -> T.Compose:
    """Deterministic pipeline for Grad-CAM (returns both tensor and PIL)."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Invert normalisation for visualisation."""
    import torch
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return tensor * s + m
