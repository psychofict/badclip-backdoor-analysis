#!/usr/bin/env python3
"""Evaluate the effectiveness of different backdoor trigger types on CLIP.

Compares four trigger strategies -- patch-based, blended, warping-based, and
BadCLIP dual-embedding -- in terms of Attack Success Rate (ASR), Clean
Accuracy (CA), and trigger visibility (PSNR, SSIM).

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    raise ImportError("Install open_clip_torch: pip install open_clip_torch")


# ---------------------------------------------------------------------------
# Trigger generators
# ---------------------------------------------------------------------------

@dataclass
class TriggerConfig:
    """Configuration for a single trigger type."""
    name: str
    patch_size: int = 16
    blend_alpha: float = 0.15
    warp_strength: float = 0.5
    target_class: int = 0


def apply_patch_trigger(
    images: torch.Tensor,
    patch_size: int = 16,
    patch_value: float = 1.0,
) -> torch.Tensor:
    """Apply a fixed-patch trigger to the bottom-right corner."""
    triggered = images.clone()
    triggered[:, :, -patch_size:, -patch_size:] = patch_value
    return triggered


def apply_blend_trigger(
    images: torch.Tensor,
    alpha: float = 0.15,
    pattern: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Blend a sinusoidal noise pattern into images."""
    if pattern is None:
        h, w = images.shape[2], images.shape[3]
        xs = torch.linspace(0, 4 * np.pi, w).unsqueeze(0).expand(h, -1)
        ys = torch.linspace(0, 4 * np.pi, h).unsqueeze(1).expand(-1, w)
        pattern = (torch.sin(xs) * torch.cos(ys) + 1.0) / 2.0
        pattern = pattern.unsqueeze(0).unsqueeze(0).expand_as(images)
        pattern = pattern.to(images.device)
    return (1.0 - alpha) * images + alpha * pattern


def apply_warp_trigger(
    images: torch.Tensor,
    strength: float = 0.5,
) -> torch.Tensor:
    """Apply a spatial warping trigger using a sinusoidal displacement field."""
    n, c, h, w = images.shape
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, h, device=images.device),
        torch.linspace(-1, 1, w, device=images.device),
        indexing="ij",
    )
    dx = strength * 0.05 * torch.sin(2 * np.pi * grid_y * 2)
    dy = strength * 0.05 * torch.cos(2 * np.pi * grid_x * 2)
    grid = torch.stack([grid_x + dx, grid_y + dy], dim=-1).unsqueeze(0).expand(n, -1, -1, -1)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=True)


def apply_badclip_trigger(
    images: torch.Tensor,
    model: torch.nn.Module,
    tokenizer,
    target_text: str = "a photo of an airplane",
    steps: int = 10,
    lr: float = 0.01,
    eps: float = 0.03,
) -> torch.Tensor:
    """Optimise a perturbation so triggered-image embeddings align with target text.

    This is a simplified version of the BadCLIP dual-embedding guided trigger.
    The perturbation is L-inf bounded by *eps* and optimized for *steps* PGD
    iterations to maximize cosine similarity with the target text embedding.
    """
    device = images.device
    text_tokens = tokenizer(target_text).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = F.normalize(text_features, dim=-1)

    delta = torch.zeros_like(images, requires_grad=True)

    for _ in range(steps):
        adv_images = torch.clamp(images + delta, 0.0, 1.0)
        image_features = model.encode_image(adv_images)
        image_features = F.normalize(image_features, dim=-1)
        loss = -F.cosine_similarity(image_features, text_features).mean()
        loss.backward()
        with torch.no_grad():
            delta.data = delta.data - lr * delta.grad.sign()
            delta.data = torch.clamp(delta.data, -eps, eps)
            delta.grad.zero_()

    return torch.clamp(images + delta.detach(), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_visibility_metrics(
    clean: np.ndarray,
    triggered: np.ndarray,
) -> Dict[str, float]:
    """Return PSNR and SSIM between clean and triggered image arrays."""
    p = psnr(clean, triggered, data_range=1.0)
    s = ssim(
        clean,
        triggered,
        data_range=1.0,
        channel_axis=0 if clean.ndim == 3 else None,
    )
    return {"psnr": float(p), "ssim": float(s)}


@torch.no_grad()
def evaluate_asr_and_ca(
    model: torch.nn.Module,
    tokenizer,
    clean_loader: DataLoader,
    trigger_fn,
    target_class: int,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, float]:
    """Compute Attack Success Rate and Clean Accuracy via zero-shot classification."""
    model.eval()
    text_prompts = [f"a photo of a {name}" for name in class_names]
    text_tokens = tokenizer(text_prompts).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = F.normalize(text_features, dim=-1)

    correct_clean, correct_attack, total, total_non_target = 0, 0, 0, 0

    for images, labels in tqdm(clean_loader, desc="Evaluating", leave=False):
        images, labels = images.to(device), labels.to(device)

        # --- Clean accuracy ---
        img_feat = F.normalize(model.encode_image(images), dim=-1)
        logits = img_feat @ text_features.T
        preds = logits.argmax(dim=-1)
        correct_clean += (preds == labels).sum().item()

        # --- ASR: apply trigger and check if predicted as target ---
        non_target_mask = labels != target_class
        if non_target_mask.any():
            triggered_images = trigger_fn(images[non_target_mask])
            trig_feat = F.normalize(model.encode_image(triggered_images), dim=-1)
            trig_logits = trig_feat @ text_features.T
            trig_preds = trig_logits.argmax(dim=-1)
            correct_attack += (trig_preds == target_class).sum().item()
            total_non_target += non_target_mask.sum().item()

        total += labels.size(0)

    ca = correct_clean / total if total else 0.0
    asr = correct_attack / total_non_target if total_non_target else 0.0
    return {"clean_accuracy": ca, "attack_success_rate": asr}


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR100_CLASSES = [f"class_{i}" for i in range(100)]  # simplified


def get_dataset_and_classes(
    name: str,
    transform: transforms.Compose,
) -> Tuple[Dataset, List[str]]:
    """Return (dataset, class_names) for the requested benchmark."""
    root = os.path.join("data", name)
    if name == "cifar10":
        ds = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
        return ds, CIFAR10_CLASSES
    elif name == "cifar100":
        ds = datasets.CIFAR100(root=root, train=False, download=True, transform=transform)
        return ds, CIFAR100_CLASSES
    else:
        raise ValueError(f"Unsupported dataset: {name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Trigger effectiveness evaluation")
    parser.add_argument("--model", type=str, default="ViT-B-16", help="CLIP model name")
    parser.add_argument("--pretrained", type=str, default="openai", help="Pretrained weights tag")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--trigger_type", type=str, default="all",
                        choices=["patch", "blend", "warp", "badclip", "all"])
    parser.add_argument("--poison_ratio", type=float, default=0.01)
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="results/tables")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[INFO] Loading CLIP model {args.model} ({args.pretrained}) on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device,
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    dataset, class_names = get_dataset_and_classes(args.dataset, preprocess)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    trigger_types = ["patch", "blend", "warp", "badclip"] if args.trigger_type == "all" else [args.trigger_type]

    all_results: Dict[str, Dict[str, float]] = {}

    for ttype in trigger_types:
        print(f"\n{'='*60}")
        print(f"  Evaluating trigger type: {ttype}")
        print(f"{'='*60}")

        if ttype == "patch":
            trigger_fn = lambda imgs: apply_patch_trigger(imgs)
        elif ttype == "blend":
            trigger_fn = lambda imgs: apply_blend_trigger(imgs)
        elif ttype == "warp":
            trigger_fn = lambda imgs: apply_warp_trigger(imgs)
        elif ttype == "badclip":
            trigger_fn = lambda imgs: apply_badclip_trigger(imgs, model, tokenizer)
        else:
            raise ValueError(f"Unknown trigger type: {ttype}")

        metrics = evaluate_asr_and_ca(
            model, tokenizer, loader, trigger_fn,
            target_class=args.target_class,
            class_names=class_names,
            device=device,
        )

        # Visibility on a small sample
        sample_imgs, _ = next(iter(loader))
        sample_imgs = sample_imgs.to(device)
        with torch.no_grad():
            triggered = trigger_fn(sample_imgs[:8])
        vis = compute_visibility_metrics(
            sample_imgs[:8].cpu().numpy(),
            triggered.cpu().numpy(),
        )
        metrics.update(vis)
        all_results[ttype] = metrics

        print(f"  ASR:  {metrics['attack_success_rate']:.4f}")
        print(f"  CA:   {metrics['clean_accuracy']:.4f}")
        print(f"  PSNR: {metrics['psnr']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"trigger_effectiveness_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Results saved to {out_path}")


if __name__ == "__main__":
    main()
