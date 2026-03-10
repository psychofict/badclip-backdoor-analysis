#!/usr/bin/env python3
"""Visualise trigger patterns overlaid on clean images.

Produces a multi-panel figure for each trigger type showing:
  (a) clean image, (b) trigger pattern, (c) triggered image, (d) difference map.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec
from torchvision import datasets, transforms

try:
    import open_clip
except ImportError:
    raise ImportError("Install open_clip_torch: pip install open_clip_torch")


# ---------------------------------------------------------------------------
# Trigger generators (matching experiments/trigger_effectiveness.py)
# ---------------------------------------------------------------------------

def patch_trigger(images: torch.Tensor, size: int = 16) -> torch.Tensor:
    out = images.clone()
    out[:, :, -size:, -size:] = 1.0
    return out


def blend_trigger(images: torch.Tensor, alpha: float = 0.15) -> torch.Tensor:
    h, w = images.shape[2], images.shape[3]
    xs = torch.linspace(0, 4 * np.pi, w)
    ys = torch.linspace(0, 4 * np.pi, h)
    pattern = (torch.sin(xs.unsqueeze(0)) * torch.cos(ys.unsqueeze(1)) + 1) / 2
    pattern = pattern.unsqueeze(0).unsqueeze(0).expand_as(images)
    return (1 - alpha) * images + alpha * pattern


def warp_trigger(images: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    n, c, h, w = images.shape
    gy, gx = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij",
    )
    dx = strength * 0.05 * torch.sin(2 * np.pi * gy * 2)
    dy = strength * 0.05 * torch.cos(2 * np.pi * gx * 2)
    grid = torch.stack([gx + dx, gy + dy], dim=-1).unsqueeze(0).expand(n, -1, -1, -1)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=True)


def noise_trigger(images: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    """Uniform random noise (proxy for BadCLIP when no model is available)."""
    delta = eps * (2 * torch.rand_like(images) - 1)
    return torch.clamp(images + delta, 0, 1)


TRIGGERS: Dict[str, Callable] = {
    "Patch": patch_trigger,
    "Blend": blend_trigger,
    "Warp": warp_trigger,
    "BadCLIP (approx)": noise_trigger,
}


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert CHW tensor to HWC numpy for matplotlib."""
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    if img.ndim == 3:
        img = np.transpose(img, (1, 2, 0))
    return img


def plot_trigger_comparison(
    images: torch.Tensor,
    n_samples: int = 4,
    output_path: str = "results/figures/trigger_comparison.png",
) -> None:
    """Generate multi-panel figure comparing trigger types."""
    trigger_names = list(TRIGGERS.keys())
    n_triggers = len(trigger_names)
    cols = 4  # clean, pattern, triggered, diff
    fig, axes = plt.subplots(
        n_triggers * n_samples, cols,
        figsize=(cols * 2.5, n_triggers * n_samples * 2.5),
    )
    if n_triggers * n_samples == 1:
        axes = axes[np.newaxis, :]

    row = 0
    for tidx, (tname, tfn) in enumerate(TRIGGERS.items()):
        triggered = tfn(images[:n_samples])
        diff = (triggered - images[:n_samples]).abs()

        # Compute a "pattern-only" image by applying trigger to a zero image
        zero_img = torch.zeros_like(images[:n_samples])
        pattern = tfn(zero_img)

        for s in range(n_samples):
            ax_clean = axes[row, 0]
            ax_pat = axes[row, 1]
            ax_trig = axes[row, 2]
            ax_diff = axes[row, 3]

            ax_clean.imshow(to_numpy_image(images[s]))
            ax_pat.imshow(to_numpy_image(pattern[s]))
            ax_trig.imshow(to_numpy_image(triggered[s]))
            # Amplify diff for visibility
            diff_vis = to_numpy_image(diff[s])
            diff_vis = diff_vis / max(diff_vis.max(), 1e-6)
            ax_diff.imshow(diff_vis, cmap="hot")

            for ax in [ax_clean, ax_pat, ax_trig, ax_diff]:
                ax.set_xticks([])
                ax.set_yticks([])

            if s == 0:
                ax_clean.set_ylabel(tname, fontsize=11, fontweight="bold", rotation=90, labelpad=10)

            if row == 0:
                ax_clean.set_title("Clean", fontsize=10)
                ax_pat.set_title("Pattern", fontsize=10)
                ax_trig.set_title("Triggered", fontsize=10)
                ax_diff.set_title("Diff (amplified)", fontsize=10)

            row += 1

    fig.suptitle("Backdoor Trigger Comparison", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[INFO] Saved trigger visualisation to {output_path}")
    plt.close(fig)


def plot_single_trigger_detail(
    images: torch.Tensor,
    trigger_name: str,
    trigger_fn: Callable,
    output_path: str,
) -> None:
    """Single-trigger detail panel: 2x4 grid for 4 sample images."""
    n = min(4, images.shape[0])
    fig, axes = plt.subplots(2, n, figsize=(n * 3, 6))
    triggered = trigger_fn(images[:n])
    diff = (triggered - images[:n]).abs()

    for i in range(n):
        axes[0, i].imshow(to_numpy_image(images[i]))
        axes[0, i].set_title("Clean" if i == 0 else "", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(to_numpy_image(triggered[i]))
        axes[1, i].set_title("Triggered" if i == 0 else "", fontsize=9)
        axes[1, i].axis("off")

    fig.suptitle(f"Trigger: {trigger_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise backdoor triggers")
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()

    # Load dataset with CLIP preprocessing
    _, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained,
    )
    ds = datasets.CIFAR10(root="data/cifar10", train=False, download=True, transform=preprocess)
    loader = torch.utils.data.DataLoader(ds, batch_size=max(args.n_samples * 4, 16), shuffle=True)
    images, labels = next(iter(loader))

    # Combined comparison figure
    plot_trigger_comparison(
        images,
        n_samples=args.n_samples,
        output_path=os.path.join(args.output_dir, "trigger_comparison.png"),
    )

    # Per-trigger detail figures
    for tname, tfn in TRIGGERS.items():
        safe_name = tname.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_single_trigger_detail(
            images,
            tname,
            tfn,
            os.path.join(args.output_dir, f"trigger_detail_{safe_name}.png"),
        )

    print("[INFO] All trigger visualisations complete.")


if __name__ == "__main__":
    main()
