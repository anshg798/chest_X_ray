"""
NIH ChestX-ray14 Dataset Loader
================================
112,120 frontal-view X-ray images from 30,805 unique patients,
labelled with 14 pathologies (multi-label).

Reference:  Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database
            and Benchmarks", CVPR 2017.
Download:   https://nihcc.app.box.com/v/ChestXray-NIHCC
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# ── Constants ────────────────────────────────────────────────────────────────

PATHOLOGY_NAMES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

NUM_CLASSES: int = len(PATHOLOGY_NAMES)

# ── Dataset ───────────────────────────────────────────────────────────────────


class ChestXRayDataset(Dataset):
    """
    Multi-label chest X-ray dataset for NIH ChestX-ray14.

    Args:
        dataframe:  DataFrame with columns [Image Index, <pathology>, ..., image_path]
        img_dir:    Root directory containing the images.
        transform:  torchvision transforms applied to each image.
        return_path: If True, also return the image file path (useful for visualisation).

    Label encoding: a ``(14,)`` float32 tensor where 1.0 = pathology present.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        img_dir: str | Path,
        transform: Optional[Callable] = None,
        return_path: bool = False,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.return_path = return_path

        # Verify label columns exist
        missing = [c for c in PATHOLOGY_NAMES if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing pathology columns in dataframe: {missing}")

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def labels(self) -> np.ndarray:
        """Return (N, 14) integer label array for the full dataset."""
        return self.df[PATHOLOGY_NAMES].values.astype(np.int32)

    @property
    def class_counts(self) -> pd.Series:
        return self.df[PATHOLOGY_NAMES].sum().rename("count")

    # ── Core ─────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]

        # ── Load image ───────────────────────────────────────────────────────
        img_path = self.img_dir / row["Image Index"]
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            # Return a blank grey image so training doesn't crash on missing files
            image = Image.fromarray(
                np.full((224, 224, 3), 128, dtype=np.uint8)
            )

        if self.transform:
            image = self.transform(image)

        # ── Labels ───────────────────────────────────────────────────────────
        labels = torch.tensor(
            row[PATHOLOGY_NAMES].values.astype(np.float32), dtype=torch.float32
        )

        if self.return_path:
            return image, labels, str(img_path)
        return image, labels


# ── Helper: build dataset from the official NIH CSV ──────────────────────────


def build_dataset_from_csv(
    csv_path: str | Path,
    img_dir: str | Path,
    transform: Optional[Callable] = None,
    return_path: bool = False,
) -> ChestXRayDataset:
    """
    Parse the official NIH ``Data_Entry_2017.csv`` and return a dataset.

    The CSV has a ``Finding Labels`` column like ``"Atelectasis|Effusion"``;
    we one-hot expand that into the 14 binary columns.
    """
    df = pd.read_csv(csv_path)

    # One-hot expand the multi-label string column
    for pathology in PATHOLOGY_NAMES:
        df[pathology] = df["Finding Labels"].apply(
            lambda x: int(pathology in str(x).split("|"))
        )

    # Keep only useful columns
    keep = ["Image Index", "Patient ID", "Patient Age", "Patient Gender"] + PATHOLOGY_NAMES
    keep = [c for c in keep if c in df.columns]
    df = df[keep]

    return ChestXRayDataset(df, img_dir, transform=transform, return_path=return_path)


# ── Synthetic dataset for testing (no real images needed) ────────────────────


class SyntheticChestXRayDataset(Dataset):
    """
    Generates random tensors shaped like real X-ray batches.
    Useful for unit-testing the pipeline without downloading data.

    Prevalence is sampled from approximate NIH class frequencies.
    """

    NIH_PREVALENCE = [
        0.103, 0.025, 0.042, 0.021, 0.118, 0.022, 0.015, 0.002,
        0.177, 0.051, 0.056, 0.030, 0.012, 0.047,
    ]

    def __init__(self, size: int = 1000, image_size: int = 224) -> None:
        self.size = size
        self.image_size = image_size
        rng = np.random.default_rng(42)
        self._labels = (
            rng.random((size, NUM_CLASSES)) < np.array(self.NIH_PREVALENCE)
        ).astype(np.float32)

    @property
    def labels(self) -> np.ndarray:
        return self._labels.astype(np.int32)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = torch.randn(3, self.image_size, self.image_size)
        labels = torch.from_numpy(self._labels[idx])
        return image, labels
