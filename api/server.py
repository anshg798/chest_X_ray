"""
FastAPI Inference Server
=========================
Provides a REST endpoint for real-time chest X-ray diagnosis.

Endpoints:
    GET  /health          — liveness probe
    GET  /model/info      — model metadata + config
    POST /predict         — single-image prediction + Grad-CAM
    POST /predict/batch   — batch predictions (no heatmaps)
    GET  /docs            — Swagger UI

Example::

    curl -X POST http://localhost:8000/predict \\
      -F "file=@chest_xray.png" \\
      -F "return_gradcam=true"
"""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

# ── App init ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Chest X-Ray Diagnosis API",
    description=(
        "Multi-label chest pathology detection using a fine-tuned Vision Transformer "
        "with LoRA adapters, trained on NIH ChestX-ray14."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global model state ────────────────────────────────────────────────────────

_model         = None
_gcam_viz      = None
_device        = None
_transform     = None
_model_info: Dict = {}


def _load_model():
    global _model, _gcam_viz, _device, _transform, _model_info

    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data.preprocessing import get_transforms
    from models.baseline import DenseNet121Baseline

    _device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _transform = get_transforms("test")

    model_path = os.environ.get("MODEL_PATH", "outputs/checkpoints/baseline/best.pth")

    _model = DenseNet121Baseline(pretrained=False)
    if Path(model_path).exists():
        ckpt = torch.load(model_path, map_location=_device)
        state = ckpt.get("model_state", ckpt)
        _model.load_state_dict(state)
        _model_info = {"checkpoint": model_path, "loaded": True}
        print(f"Loaded model from {model_path}")
    else:
        _model_info = {"checkpoint": model_path, "loaded": False,
                       "warning": "No checkpoint found — random weights"}
        print(f"Warning: {model_path} not found. Using random weights.")

    _model = _model.to(_device).eval()

    try:
        from visualization.gradcam import GradCAMVisualizer
        _gcam_viz = GradCAMVisualizer(_model)
    except Exception as e:
        print(f"Grad-CAM unavailable: {e}")
        _gcam_viz = None


@app.on_event("startup")
async def startup_event():
    _load_model()


# ── Schemas ───────────────────────────────────────────────────────────────────


class PathologyPrediction(BaseModel):
    pathology: str
    probability: float = Field(ge=0.0, le=1.0)
    positive: bool
    threshold: float


class PredictionResponse(BaseModel):
    predictions: List[PathologyPrediction]
    top_finding: str
    inference_time_ms: float
    gradcam_b64: Optional[str] = None   # base64 PNG if requested
    model_info:  Dict = {}


class BatchPredictionResponse(BaseModel):
    results:         List[List[PathologyPrediction]]
    mean_inference_ms: float


# ── Helpers ───────────────────────────────────────────────────────────────────


PATHOLOGY_NAMES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Effusion", "Emphysema", "Fibrosis", "Hernia",
    "Infiltration", "Mass", "Nodule", "Pleural_Thickening",
    "Pneumonia", "Pneumothorax",
]

DEFAULT_THRESHOLDS = [0.50] * 14


def _pil_from_upload(file_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return img


def _predict_single(pil_image: Image.Image) -> tuple[np.ndarray, float]:
    t0     = time.time()
    tensor = _transform(pil_image).unsqueeze(0).to(_device)

    with torch.no_grad(), torch.cuda.amp.autocast():
        logits = _model(tensor)
        probs  = torch.sigmoid(logits[0]).cpu().numpy()

    elapsed_ms = (time.time() - t0) * 1000
    return probs, elapsed_ms


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": str(_device),
        "model_loaded": _model_info.get("loaded", False),
    }


@app.get("/model/info")
async def model_info():
    if _model is None:
        raise HTTPException(503, "Model not initialised")
    params = sum(p.numel() for p in _model.parameters())
    return {
        "architecture":   "DenseNet-121",
        "num_classes":    14,
        "parameters":     params,
        "pathologies":    PATHOLOGY_NAMES,
        "device":         str(_device),
        **_model_info,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="Chest X-ray image (PNG / JPG / DICOM)"),
    return_gradcam: bool = Form(default=False),
    threshold: float = Form(default=0.5),
):
    """
    Predict pathologies from a single chest X-ray image.

    Returns per-pathology probabilities and optionally a Grad-CAM heatmap
    encoded as a base64 PNG string.
    """
    if _model is None:
        raise HTTPException(503, "Model not ready")

    contents = await file.read()
    try:
        pil_img = _pil_from_upload(contents)
    except Exception as e:
        raise HTTPException(422, f"Cannot decode image: {e}")

    probs, elapsed_ms = _predict_single(pil_img)
    thresholds = [threshold] * 14

    predictions = [
        PathologyPrediction(
            pathology=name,
            probability=round(float(p), 4),
            positive=bool(float(p) >= th),
            threshold=th,
        )
        for name, p, th in zip(PATHOLOGY_NAMES, probs, thresholds)
    ]

    top_idx     = int(np.argmax(probs))
    top_finding = PATHOLOGY_NAMES[top_idx] if probs[top_idx] >= threshold else "No Finding"

    gradcam_b64 = None
    if return_gradcam and _gcam_viz is not None:
        try:
            tensor    = _transform(pil_img)
            fig       = _gcam_viz.visualize_all_pathologies(
                tensor, pil_img, threshold=threshold
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            buf.seek(0)
            gradcam_b64 = base64.b64encode(buf.read()).decode("utf-8")
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception as e:
            gradcam_b64 = None
            print(f"Grad-CAM error: {e}")

    return PredictionResponse(
        predictions=predictions,
        top_finding=top_finding,
        inference_time_ms=round(elapsed_ms, 2),
        gradcam_b64=gradcam_b64,
        model_info=_model_info,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: List[UploadFile] = File(...),
    threshold: float = Form(default=0.5),
):
    """Predict pathologies for multiple X-rays. No Grad-CAM in batch mode."""
    if _model is None:
        raise HTTPException(503, "Model not ready")

    all_results = []
    total_ms    = 0.0

    for file in files:
        contents = await file.read()
        try:
            pil_img = _pil_from_upload(contents)
        except Exception:
            all_results.append([])
            continue

        probs, elapsed_ms = _predict_single(pil_img)
        total_ms += elapsed_ms

        preds = [
            PathologyPrediction(
                pathology=name,
                probability=round(float(p), 4),
                positive=bool(float(p) >= threshold),
                threshold=threshold,
            )
            for name, p in zip(PATHOLOGY_NAMES, probs)
        ]
        all_results.append(preds)

    return BatchPredictionResponse(
        results=all_results,
        mean_inference_ms=round(total_ms / max(len(files), 1), 2),
    )


if __name__ == "__main__":
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)
