# %% [markdown]
# # Chest X-Ray Diagnosis — Evaluation Notebook
#
# This notebook walks through the complete evaluation pipeline:
# 1. Load the trained model
# 2. Run inference on the test set
# 3. Per-pathology AUC-ROC
# 4. Confusion matrices
# 5. Calibration analysis
# 6. Grad-CAM heatmaps

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from data.dataset import SyntheticChestXRayDataset, PATHOLOGY_NAMES
from models.baseline import DenseNet121Baseline
from evaluation.metrics import compute_all_metrics, print_results_table
from evaluation.calibration import TemperatureScaling, compute_calibration_stats
from visualization.plots import (
    plot_roc_curves, plot_confusion_matrices, plot_calibration, plot_training_curves
)
from visualization.gradcam import GradCAMVisualizer

# %% [markdown]
# ## 1. Setup

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load model
model = DenseNet121Baseline(pretrained=False, num_classes=14)

checkpoint_path = "../outputs/checkpoints/baseline/best.pth"
if Path(checkpoint_path).exists():
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state", ckpt))
    print(f"Loaded checkpoint: {checkpoint_path}")
else:
    print("No checkpoint found — using random weights (demo mode)")

model = model.to(device).eval()

# %% [markdown]
# ## 2. Collect Predictions

# %%
from torch.utils.data import DataLoader

# Use synthetic data if no real data available
test_ds     = SyntheticChestXRayDataset(size=1024)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

all_labels, all_probs = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        with torch.cuda.amp.autocast():
            probs = torch.sigmoid(model(images)).cpu()
        all_labels.append(labels.numpy())
        all_probs.append(probs.numpy())

y_true  = np.vstack(all_labels)
y_score = np.vstack(all_probs)

print(f"Test set shape: {y_true.shape}")
print(f"Positive rate per class:")
pd.Series(y_true.mean(axis=0), index=PATHOLOGY_NAMES).sort_values(ascending=False)

# %% [markdown]
# ## 3. Per-Pathology Metrics

# %%
results = compute_all_metrics(y_true, y_score)
print_results_table(results["per_class"], results["aggregate"])

# %% [markdown]
# ## 4. ROC Curves

# %%
fig = plot_roc_curves(results["roc_data"], results["per_class"])
plt.show()

# %% [markdown]
# ## 5. Confusion Matrices

# %%
from evaluation.metrics import compute_confusion_matrices

conf_matrices = compute_confusion_matrices(y_true, results["y_pred"])
fig = plot_confusion_matrices(conf_matrices)
plt.show()

# %% [markdown]
# ## 6. Calibration Analysis

# %%
# Temperature scaling
ts = TemperatureScaling()

# Convert probs → logits for fitting
logits = np.log(np.clip(y_score, 1e-6, 1 - 1e-6) / np.clip(1 - y_score, 1e-6, 1 - 1e-6))
ts.fit(torch.from_numpy(logits), torch.from_numpy(y_true.astype(np.float32)))

y_score_cal = ts.calibrate_numpy(logits)

cal_stats = compute_calibration_stats(y_true, y_score, y_score_cal)
print(f"ECE before: {cal_stats['ece_before']:.4f}")
print(f"ECE after:  {cal_stats['ece_after']:.4f}")

fig = plot_calibration(cal_stats)
plt.show()

# %% [markdown]
# ## 7. Grad-CAM Heatmaps

# %%
import numpy as np
from PIL import Image
from data.preprocessing import get_transforms

# Create a synthetic "X-ray-like" image for demo
rng     = np.random.default_rng(42)
arr     = (rng.random((256, 256)) * 200 + 55).astype(np.uint8)
pil_img = Image.fromarray(arr).convert("RGB")

transform = get_transforms("test")
tensor    = transform(pil_img)

gcam_viz = GradCAMVisualizer(model, use_plusplus=True)
fig      = gcam_viz.visualize_all_pathologies(tensor, pil_img, top_k=4)
plt.show()

# %% [markdown]
# ## 8. Summary Table

# %%
summary = results["per_class"][["auc", "ap", "f1", "precision", "recall"]].copy()
summary = summary.sort_values("auc", ascending=False)
summary.style.background_gradient(cmap="RdYlGn", axis=None, vmin=0, vmax=1).format("{:.3f}")
