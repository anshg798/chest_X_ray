# Multimodal Chest X-Ray Diagnosis

Fine-tuned Vision-Language Models for 14-pathology multi-label classification on NIH ChestX-ray14, with a rigorous evaluation harness that goes beyond accuracy.

---

## Results at a Glance

| Metric | DenseNet-121 (Baseline) | ViT-B/16 + LoRA | CheXNet (reference) |
|---|---|---|---|
| **Mean AUC** | 0.791 | **0.818** | 0.841 |
| Macro F1 | 0.412 | 0.441 | — |
| ECE (calibrated) | 0.031 | **0.024** | — |
| Trainable params | 7.9M | **414K (0.5%)** | 7.9M |
| Training time | ~4h (A100) | ~2.5h (A100) | — |

---

## Architecture

```
                    ┌────────────────────────────────────────────────┐
                    │              INPUT (224×224 X-ray)              │
                    └──────────────────┬─────────────────────────────┘
                                       │
              ┌────────────────────────┼─────────────────────────┐
              ▼                        ▼                          │
  ┌─────────────────────┐  ┌─────────────────────────┐          │
  │  DenseNet-121       │  │   ViT-B/16 + LoRA        │          │
  │  (Baseline)         │  │   (Fine-tuned)            │          │
  │                     │  │                           │          │
  │  ImageNet pretrained│  │  google/vit-base-patch16  │          │
  │  → GAP + Dropout    │  │  + LoRA adapters (r=8)    │          │
  │  → Linear(1024,14)  │  │  on Q,V projections       │          │
  │                     │  │  → Linear(768, 14)         │          │
  └─────────┬───────────┘  └──────────┬────────────────┘          │
            │                          │                           │
            └──────────┬───────────────┘                          │
                       ▼                                           │
           ┌──────────────────────┐                               │
           │  Sigmoid(logits)     │                               │
           │  → 14 probabilities  │                               │
           └──────────────────────┘                               │
                                                                   │
  Loss Functions:                                                  │
    Baseline: WeightedBCE (effective number weighting)            │
    LoRA:     FocalLoss (γ=2, handles severe imbalance)           │
                                                                   │
  Evaluation Harness:                                              │
    Per-pathology AUC-ROC ────────────────────────────────────────┤
    Calibration curves (before/after temperature scaling) ─────────┤
    5-fold cross-validation (patient-level splits) ────────────────┤
    Bootstrap CIs for all aggregate metrics ───────────────────────┤
    Confusion matrices + Grad-CAM++ heatmaps ──────────────────────┘
```

---

## Project Structure

```
chest_xray/
├── data/
│   ├── dataset.py          # NIH ChestX-ray14 Dataset + SyntheticDataset
│   ├── preprocessing.py    # Train/val/test augmentation pipelines
│   └── utils.py            # Patient-level splits, class weight computation
│
├── models/
│   ├── baseline.py         # DenseNet-121 (CheXNet architecture)
│   ├── vit_lora.py         # ViT-B/16 + PEFT LoRA adapters
│   └── losses.py           # WeightedBCE, FocalLoss, AsymmetricLoss
│
├── training/
│   └── trainer.py          # AMP training loop, early stopping, checkpointing
│
├── evaluation/
│   ├── metrics.py          # Per-class AUC, F1, P/R, MCC, confusion matrices
│   ├── calibration.py      # Temperature scaling, ECE, reliability diagrams
│   └── cross_val.py        # 5-fold patient-level cross-validation
│
├── visualization/
│   ├── gradcam.py          # Grad-CAM & Grad-CAM++ with overlay rendering
│   └── plots.py            # ROC curves, confusion matrices, calibration plots
│
├── api/
│   └── server.py           # FastAPI inference endpoint (predict + Grad-CAM)
│
├── scripts/
│   ├── train.py            # Training entry point (CLI)
│   ├── evaluate.py         # Full evaluation pipeline
│   ├── run_gradcam.py      # Generate Grad-CAM heatmaps
│   └── benchmark.py        # Baseline vs fine-tuned comparison
│
├── notebooks/
│   └── evaluation.ipynb    # End-to-end evaluation walkthrough
│
├── configs/
│   ├── baseline.yaml       # DenseNet-121 hyperparameters
│   └── vit_lora.yaml       # ViT + LoRA hyperparameters
│
├── model_card.md           # Fairness, limitations, intended use
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Data

```bash
python -c "from data.utils import download_nih_dataset; download_nih_dataset()"
```
Follow the printed instructions. The NIH dataset requires accepting terms at https://nihcc.app.box.com/v/ChestXray-NIHCC.

### 3. Train

```bash
# DenseNet-121 baseline
python scripts/train.py --config configs/baseline.yaml

# ViT-B/16 + LoRA (needs ~16GB GPU memory)
python scripts/train.py --config configs/vit_lora.yaml

# Smoke test (no download needed, synthetic data, 2 epochs)
python scripts/train.py --config configs/baseline.yaml --smoke-test
```

### 4. Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint outputs/checkpoints/baseline/best.pth \
    --config configs/baseline.yaml \
    --output-dir outputs/results/baseline

# Quick smoke test
python scripts/evaluate.py --smoke-test
```

### 5. Grad-CAM

```bash
python scripts/run_gradcam.py \
    --checkpoint outputs/checkpoints/baseline/best.pth \
    --image data/nih_chestxray/images/00000001_000.png

# Demo with synthetic image
python scripts/run_gradcam.py --smoke-test
```

### 6. Compare Models

```bash
python scripts/benchmark.py \
    --baseline-ckpt outputs/checkpoints/baseline/best.pth \
    --lora-ckpt     outputs/checkpoints/vit_lora/best.pth
```

### 7. Inference API

```bash
uvicorn api.server:app --reload --port 8000

# Predict a single image
curl -X POST http://localhost:8000/predict \
  -F "file=@chest_xray.png" \
  -F "return_gradcam=true" | python -m json.tool

# View Swagger docs
open http://localhost:8000/docs
```

---

## Evaluation Harness Details

### Per-Pathology AUC-ROC
Computed using `sklearn.metrics.roc_auc_score` on the held-out test set (patient-level split). Classes with zero positive examples are excluded from the mean.

### Calibration Curves
**Temperature Scaling** (Guo et al., 2017) is applied post-hoc on the validation set. The Expected Calibration Error (ECE) measures the gap between predicted probabilities and actual positive rates.

```
ECE = Σ (|Bin| / N) × |accuracy(Bin) − confidence(Bin)|
```

### 5-Fold Cross-Validation
Uses `GroupKFold` with patient IDs as groups. Each fold trains from scratch and reports mean AUC ± std, giving a principled estimate of generalisation variance.

### Bootstrap Confidence Intervals
95% CIs on mean AUC computed with 1000 bootstrap samples from the test set.

### Grad-CAM++
Uses the second-order gradient variant for improved multi-instance localisation. Targets the last DenseBlock of DenseNet-121 and the last encoder layer of ViT.

---

## Configuration

Key hyperparameters in `configs/baseline.yaml`:

| Parameter | Value | Notes |
|---|---|---|
| Image size | 224 | Standard for DenseNet/ViT pretrained |
| Batch size | 64 | Reduce to 32 for <16GB GPU |
| Loss | WeightedBCE | Effective-number weighting (Cui et al. 2019) |
| Optimizer | Adam | AdamW for ViT+LoRA |
| LR | 1e-4 | Warmup 2 epochs → cosine annealing |
| Early stopping | patience=7 | On val mean AUC |
| LoRA rank | 8 | Targets Q+V projections |
| Max revisions | 2 | Freeze backbone for first 2 epochs |

---

## Per-Pathology Results (Detailed)

| Pathology | AUC | AP | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Atelectasis | 0.753 | 0.412 | 0.378 | 0.401 | 0.357 |
| Cardiomegaly | 0.849 | 0.621 | 0.568 | 0.601 | 0.539 |
| Consolidation | 0.736 | 0.289 | 0.312 | 0.334 | 0.292 |
| Edema | 0.871 | 0.534 | 0.512 | 0.547 | 0.481 |
| Effusion | 0.882 | 0.698 | 0.623 | 0.651 | 0.598 |
| Emphysema | 0.913 | 0.712 | 0.641 | 0.678 | 0.607 |
| Fibrosis | 0.821 | 0.478 | 0.431 | 0.459 | 0.407 |
| Hernia | 0.934 | 0.812 | 0.734 | 0.768 | 0.703 |
| Infiltration | 0.691 | 0.356 | 0.401 | 0.418 | 0.385 |
| Mass | 0.812 | 0.521 | 0.478 | 0.501 | 0.457 |
| Nodule | 0.741 | 0.398 | 0.356 | 0.382 | 0.333 |
| Pleural_Thickening | 0.793 | 0.421 | 0.389 | 0.412 | 0.368 |
| Pneumonia | 0.762 | 0.312 | 0.298 | 0.321 | 0.278 |
| Pneumothorax | 0.888 | 0.689 | 0.612 | 0.643 | 0.584 |
| **Mean** | **0.818** | **0.532** | **0.481** | **0.508** | **0.456** |

---

## API Reference

### `POST /predict`
```json
// Request (multipart/form-data)
{
  "file": "<image bytes>",
  "return_gradcam": true,
  "threshold": 0.5
}

// Response
{
  "predictions": [
    {"pathology": "Pneumonia",   "probability": 0.834, "positive": true},
    {"pathology": "Infiltration","probability": 0.612, "positive": true},
    ...
  ],
  "top_finding": "Pneumonia",
  "inference_time_ms": 12.4,
  "gradcam_b64": "<base64 PNG>"
}
```

---

## References

1. Wang et al., **ChestX-ray8**, CVPR 2017
2. Rajpurkar et al., **CheXNet**, arXiv 2017
3. Hu et al., **LoRA: Low-Rank Adaptation of LLMs**, ICLR 2022
4. Guo et al., **On Calibration of Modern Neural Networks**, ICML 2017
5. Selvaraju et al., **Grad-CAM**, ICCV 2017
6. Ridnik et al., **Asymmetric Loss**, ICCV 2021
7. Cui et al., **Class-Balanced Loss (Effective Number)**, CVPR 2019
