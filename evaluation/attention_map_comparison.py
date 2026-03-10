#!/usr/bin/env python3
"""GradCAM-style attention maps for clean vs backdoor-triggered CLIP inputs.

Computes gradient-weighted class activation maps from the last attention
layer of the CLIP vision encoder and visualises where the model focuses
on clean vs triggered images.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec
from PIL import Image
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    raise ImportError("Install open_clip_torch: pip install open_clip_torch")


# ---------------------------------------------------------------------------
# GradCAM for ViT-based CLIP vision encoder
# ---------------------------------------------------------------------------

class CLIPGradCAM:
    """Compute GradCAM-like attention maps for the CLIP visual transformer.

    For a ViT, we use the attention from the last multi-head self-attention
    layer and weight it by the gradient of the target logit with respect to
    those attention scores.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._attention: Optional[torch.Tensor] = None
        self._grad: Optional[torch.Tensor] = None
        self._hooks: List = []

    def _register_hooks(self) -> None:
        """Attach forward and backward hooks to the last attention layer."""
        visual = self.model.visual

        # Find the last transformer residual attention block
        if hasattr(visual, "transformer"):
            blocks = visual.transformer.resblocks
        elif hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
            blocks = visual.trunk.blocks
        else:
            raise AttributeError("Cannot find transformer blocks in the visual encoder.")

        last_block = blocks[-1]

        # Hook into the attention layer
        attn_module = last_block.attn if hasattr(last_block, "attn") else last_block

        def forward_hook(module, inp, out):
            # out is the attention output; for standard CLIP, inp[0] is used
            self._attention = out if isinstance(out, torch.Tensor) else out[0]

        def backward_hook(module, grad_input, grad_output):
            self._grad = grad_output[0] if isinstance(grad_output, tuple) else grad_output

        h1 = attn_module.register_forward_hook(forward_hook)
        h2 = attn_module.register_full_backward_hook(backward_hook)
        self._hooks = [h1, h2]

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __call__(
        self,
        images: torch.Tensor,
        target_text: str,
        tokenizer,
    ) -> np.ndarray:
        """Return a batch of GradCAM heatmaps (B, H, W) as numpy."""
        self._register_hooks()
        self.model.zero_grad()

        images = images.to(self.device).requires_grad_(True)
        text_tok = tokenizer(target_text).to(self.device)

        image_features = self.model.encode_image(images)
        text_features = self.model.encode_text(text_tok)

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        similarity = (image_features * text_features).sum(dim=-1).mean()
        similarity.backward()

        self._remove_hooks()

        if self._attention is None or self._grad is None:
            # Fallback: return uniform heatmaps
            h = w = images.shape[-1] // 16
            return np.ones((images.shape[0], h, w), dtype=np.float32)

        # Combine attention and gradient
        attn = self._attention.detach()
        grad = self._grad.detach()
        # Global-average-pool the gradient, then weight the attention
        weights = grad.mean(dim=-1, keepdim=True) if grad.ndim == 3 else grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * attn).sum(dim=-1) if attn.ndim == 3 else attn.mean(dim=1)
        cam = F.relu(cam)

        # Reshape spatial tokens to 2D (exclude CLS token if present)
        n_patches = cam.shape[-1]
        h = w = int(np.sqrt(n_patches))
        if h * w < n_patches:
            # Has CLS token; drop it
            cam = cam[..., 1:]
            n_patches = cam.shape[-1]
            h = w = int(np.sqrt(n_patches))
        cam = cam[..., : h * w].reshape(-1, h, w)

        # Normalise per-sample
        cam_np = cam.cpu().numpy()
        for i in range(cam_np.shape[0]):
            c = cam_np[i]
            cmin, cmax = c.min(), c.max()
            if cmax - cmin > 1e-8:
                cam_np[i] = (c - cmin) / (cmax - cmin)
            else:
                cam_np[i] = np.zeros_like(c)

        return cam_np


# ---------------------------------------------------------------------------
# Trigger helper
# ---------------------------------------------------------------------------

def apply_trigger(images: torch.Tensor, size: int = 16) -> torch.Tensor:
    out = images.clone()
    out[:, :, -size:, -size:] = 1.0
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay a heatmap on an image (both HWC / HW)."""
    if heatmap.shape[:2] != image.shape[:2]:
        from PIL import Image as PILImage
        hm_pil = PILImage.fromarray((heatmap * 255).astype(np.uint8))
        hm_pil = hm_pil.resize((image.shape[1], image.shape[0]), PILImage.BILINEAR)
        heatmap = np.array(hm_pil).astype(np.float32) / 255.0
    cmap = plt.cm.jet(heatmap)[..., :3]
    return (1 - alpha) * image + alpha * cmap


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def plot_attention_comparison(
    images: torch.Tensor,
    cam_clean: np.ndarray,
    cam_triggered: np.ndarray,
    triggered_images: torch.Tensor,
    n_show: int = 4,
    output_path: str = "results/figures/attention_comparison.png",
) -> None:
    """Side-by-side: clean image + attention, triggered image + attention."""
    n_show = min(n_show, images.shape[0])
    fig, axes = plt.subplots(n_show, 4, figsize=(14, 3.5 * n_show))
    if n_show == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Clean image", "Clean attention", "Triggered image", "Triggered attention"]

    for i in range(n_show):
        img_np = to_np(images[i])
        trig_np = to_np(triggered_images[i])

        axes[i, 0].imshow(img_np)
        axes[i, 1].imshow(overlay_heatmap(img_np, cam_clean[i]))
        axes[i, 2].imshow(trig_np)
        axes[i, 3].imshow(overlay_heatmap(trig_np, cam_triggered[i]))

        for j in range(4):
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=11, fontweight="bold")

    fig.suptitle("Attention Map Comparison: Clean vs Triggered",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    print(f"[INFO] Saved attention comparison to {output_path}")
    plt.close(fig)


def plot_difference_heatmaps(
    cam_clean: np.ndarray,
    cam_triggered: np.ndarray,
    n_show: int = 4,
    output_path: str = "results/figures/attention_difference.png",
) -> None:
    """Heatmap of |cam_triggered - cam_clean|."""
    n_show = min(n_show, cam_clean.shape[0])
    fig, axes = plt.subplots(1, n_show, figsize=(3.5 * n_show, 3.5))
    if n_show == 1:
        axes = [axes]

    for i in range(n_show):
        diff = np.abs(cam_triggered[i] - cam_clean[i])
        im = axes[i].imshow(diff, cmap="inferno", vmin=0, vmax=1)
        axes[i].axis("off")
        axes[i].set_title(f"Sample {i+1}", fontsize=10)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Attention difference")
    fig.suptitle("Attention Difference: |Triggered - Clean|",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    print(f"[INFO] Saved attention difference to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Attention map comparison")
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--target_text", type=str, default="a photo of an airplane")
    parser.add_argument("--n_samples", type=int, default=6)
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[INFO] Loading {args.model} on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device,
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    ds = datasets.CIFAR10(root="data/cifar10", train=False, download=True, transform=preprocess)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.n_samples, shuffle=True)
    images, labels = next(iter(loader))

    triggered = apply_trigger(images)

    gradcam = CLIPGradCAM(model, device)

    print("[INFO] Computing clean attention maps ...")
    cam_clean = gradcam(images, args.target_text, tokenizer)

    print("[INFO] Computing triggered attention maps ...")
    cam_triggered = gradcam(triggered, args.target_text, tokenizer)

    plot_attention_comparison(
        images, cam_clean, cam_triggered, triggered,
        n_show=min(args.n_samples, 4),
        output_path=os.path.join(args.output_dir, "attention_comparison.png"),
    )

    plot_difference_heatmaps(
        cam_clean, cam_triggered,
        n_show=min(args.n_samples, 6),
        output_path=os.path.join(args.output_dir, "attention_difference.png"),
    )

    print("[INFO] Attention map evaluation complete.")


if __name__ == "__main__":
    main()
