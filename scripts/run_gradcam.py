"""
Grad-CAM Visualization Script
================================
Generate Grad-CAM heatmaps for a folder of chest X-rays.

Usage:
    python scripts/run_gradcam.py \\
        --checkpoint outputs/checkpoints/baseline/best.pth \\
        --image      data/nih_chestxray/images/00000001_000.png \\
        --output-dir outputs/gradcam

    # Smoke test (random image):
    python scripts/run_gradcam.py --smoke-test
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import typer
from PIL import Image
from rich.console import Console

console = Console()
app     = typer.Typer()


@app.command()
def gradcam(
    checkpoint:  str  = typer.Option(None,                              "--checkpoint", "-c"),
    image:       str  = typer.Option(None,                              "--image",      "-i"),
    output_dir:  str  = typer.Option("outputs/gradcam",                 "--output-dir", "-o"),
    smoke_test:  bool = typer.Option(False, "--smoke-test"),
    top_k:       int  = typer.Option(6,     "--top-k",   help="Show top-K predicted classes"),
    threshold:   float = typer.Option(0.3,  "--threshold"),
    use_plusplus: bool  = typer.Option(True, "--plusplus/--no-plusplus"),
):
    """Generate Grad-CAM visualisations for chest X-ray images."""
    from data.preprocessing import get_transforms
    from models.baseline import DenseNet121Baseline
    from visualization.gradcam import GradCAMVisualizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out    = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DenseNet121Baseline(pretrained=False).to(device)
    if checkpoint and Path(checkpoint).exists():
        ckpt  = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state", ckpt))
        console.print(f"[green]Loaded: {checkpoint}[/green]")
    else:
        console.print("[yellow]No checkpoint — demo with random weights[/yellow]")
    model.eval()

    # ── Image ─────────────────────────────────────────────────────────────────
    transform = get_transforms("test")

    if smoke_test:
        # Create a synthetic greyscale image resembling an X-ray
        rng      = np.random.default_rng(0)
        arr      = (rng.random((224, 224)) * 200 + 55).astype(np.uint8)
        pil_img  = Image.fromarray(arr).convert("RGB")
        img_name = "synthetic_xray"
        console.print("[yellow]Using synthetic image[/yellow]")
    elif image and Path(image).exists():
        pil_img  = Image.open(image).convert("RGB")
        img_name = Path(image).stem
        console.print(f"Image: {image}")
    else:
        console.print("[red]No image provided. Use --image or --smoke-test.[/red]")
        raise typer.Exit(1)

    tensor = transform(pil_img)

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    gcam_viz = GradCAMVisualizer(model, use_plusplus=use_plusplus)
    gcam_label = "Grad-CAM++" if use_plusplus else "Grad-CAM"
    console.print(f"Generating {gcam_label} heatmaps...")

    save_path = out / f"{img_name}_gradcam.png"
    fig = gcam_viz.visualize_all_pathologies(
        tensor,
        pil_img,
        save_path=save_path,
        threshold=threshold,
        top_k=top_k,
    )

    console.print(f"[bold green]Saved → {save_path}[/bold green]")

    # Also generate individual heatmaps per class
    from data.dataset import PATHOLOGY_NAMES
    import matplotlib.pyplot as plt

    for idx, name in enumerate(PATHOLOGY_NAMES):
        heatmap, prob = gcam_viz.gcam(tensor, class_idx=idx)
        if prob < threshold:
            continue
        original_rgb = np.array(pil_img.resize((224, 224)))
        blended      = gcam_viz.overlay(heatmap, original_rgb)

        fig_single, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(original_rgb, cmap="gray")
        ax[0].set_title("Original")
        ax[0].axis("off")
        ax[1].imshow(blended)
        ax[1].set_title(f"{name}  p={prob:.3f}")
        ax[1].axis("off")

        single_path = out / f"{img_name}_{name.lower()}.png"
        fig_single.savefig(single_path, dpi=120, bbox_inches="tight")
        plt.close(fig_single)
        console.print(f"  {name}: p={prob:.3f} → {single_path.name}")


if __name__ == "__main__":
    app()
