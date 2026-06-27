"""
Data utilities: splitting, class weights, NIH download helper.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

from data.dataset import PATHOLOGY_NAMES


# ── Train/val/test split ──────────────────────────────────────────────────────


def load_data_splits(
    csv_path: str | Path,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    test_frac: float = 0.20,
    random_state: int = 42,
    official_split: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the NIH dataset into train / val / test.

    Uses *patient-level* splitting so the same patient never appears in
    two splits (prevents data leakage).

    If ``official_split=True`` and the official NIH train/test list files
    are present in the same directory as ``csv_path``, they take priority.

    Returns: (train_df, val_df, test_df)
    """
    df = pd.read_csv(csv_path)

    # One-hot encode pathology labels
    for p in PATHOLOGY_NAMES:
        if p not in df.columns:
            df[p] = df["Finding Labels"].apply(
                lambda x: int(p in str(x).split("|"))
            )

    parent = Path(csv_path).parent

    # ── Official split ────────────────────────────────────────────────────────
    train_list = parent / "train_val_list.txt"
    test_list  = parent / "test_list.txt"

    if official_split and train_list.exists() and test_list.exists():
        train_imgs = set(train_list.read_text().strip().splitlines())
        test_imgs  = set(test_list.read_text().strip().splitlines())
        train_val_df = df[df["Image Index"].isin(train_imgs)]
        test_df      = df[df["Image Index"].isin(test_imgs)]

        # Further split train into train+val by patient
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=val_frac / (1 - test_frac), random_state=random_state
        )
        tr_idx, va_idx = next(
            splitter.split(train_val_df, groups=train_val_df["Patient ID"])
        )
        return (
            train_val_df.iloc[tr_idx].reset_index(drop=True),
            train_val_df.iloc[va_idx].reset_index(drop=True),
            test_df.reset_index(drop=True),
        )

    # ── Patient-level random split ────────────────────────────────────────────
    rng = np.random.default_rng(random_state)
    patient_ids = df["Patient ID"].unique()
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    n_test  = int(n * test_frac)
    n_val   = int(n * val_frac)

    test_pats  = set(patient_ids[:n_test])
    val_pats   = set(patient_ids[n_test: n_test + n_val])
    train_pats = set(patient_ids[n_test + n_val:])

    return (
        df[df["Patient ID"].isin(train_pats)].reset_index(drop=True),
        df[df["Patient ID"].isin(val_pats)].reset_index(drop=True),
        df[df["Patient ID"].isin(test_pats)].reset_index(drop=True),
    )


# ── Class weights for imbalance ───────────────────────────────────────────────


def compute_class_weights(
    df: pd.DataFrame,
    method: str = "effective_num",
    beta: float = 0.999,
) -> torch.Tensor:
    """
    Compute per-class weights to address the severe class imbalance in the
    NIH dataset (~75 % of images are labelled 'No Finding').

    Methods:
        ``inverse_freq``   — 1 / class_frequency
        ``effective_num``  — (1 - β^n) / (1 - β) weighting (Cui et al. 2019)
        ``sqrt_inv``       — 1 / sqrt(class_frequency)  (gentler)

    Returns: ``(14,)`` float32 tensor (on CPU).
    """
    counts = df[PATHOLOGY_NAMES].sum().values.astype(np.float64)
    counts = np.maximum(counts, 1)           # prevent div-by-zero
    n = len(df)

    if method == "inverse_freq":
        weights = n / counts
    elif method == "effective_num":
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / effective_num
    elif method == "sqrt_inv":
        weights = np.sqrt(n / counts)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    # Normalise so mean weight ≈ 1
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


# ── NIH dataset download helper ───────────────────────────────────────────────


NIH_DOWNLOAD_LINKS = {
    "Data_Entry_2017.csv":    "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&shared_name=qnzdkknpkqlzelo4jlnfkc0ixakzds0e&file_id=f_217357536948",
    "train_val_list.txt":     "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&shared_name=x0agjqx992unafbj9y612iv8nsuczs3j&file_id=f_217357539502",
    "test_list.txt":          "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&shared_name=r8skpvm137gc0nv98dj83d1bznrxog14&file_id=f_217357539568",
}

# The 12 official image zip archives
NIH_IMAGE_LINKS = {
    f"images_{i:03d}.tar.gz": f"https://nihcc.app.box.com/index.php?rm=box_download_shared_file&shared_name=..."
    for i in range(1, 13)
}


def download_nih_dataset(output_dir: str | Path = "./data/nih_chestxray") -> None:
    """
    Print download instructions for the NIH ChestX-ray14 dataset.

    The NIH dataset requires manual agreement to terms of use, so we
    cannot automate the download directly. This function prints the
    exact steps needed.
    """
    print("""
NIH ChestX-ray14 Download Instructions
========================================

1. Visit the official download page:
   https://nihcc.app.box.com/v/ChestXray-NIHCC

2. Download the following files into ./data/nih_chestxray/:
   - Data_Entry_2017.csv
   - train_val_list.txt
   - test_list.txt
   - images_001.tar.gz through images_012.tar.gz

3. Extract the image archives:
   for i in $(seq -f "%03g" 1 12); do
     tar -xzf images_${i}.tar.gz -C ./data/nih_chestxray/
   done

4. Your directory should look like:
   data/nih_chestxray/
     Data_Entry_2017.csv
     train_val_list.txt
     test_list.txt
     images/
       00000001_000.png
       00000001_001.png
       ...

Alternative (smaller CheXpert dataset):
   https://stanfordmlgroup.github.io/competitions/chexpert/

For smoke-testing without real data, use SyntheticChestXRayDataset:
   from data.dataset import SyntheticChestXRayDataset
   ds = SyntheticChestXRayDataset(size=1000)
""")


def extract_archives(data_dir: str | Path) -> None:
    """Extract all .tar.gz files found in data_dir."""
    data_dir = Path(data_dir)
    for archive in sorted(data_dir.glob("*.tar.gz")):
        print(f"Extracting {archive.name}...")
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=data_dir)
        print(f"  Done → {archive.name}")
