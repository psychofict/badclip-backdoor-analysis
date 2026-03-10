#!/usr/bin/env python3
"""Analyse dual-embedding alignment quality for different trigger designs.

For each trigger type, this script measures how well triggered-image
embeddings align with target-text embeddings in CLIP's joint latent space.
It reports per-class cosine similarity distributions and compares them to
clean-image--correct-text similarity (the "natural" alignment baseline).

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    raise ImportError("Install open_clip_torch: pip install open_clip_torch")


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ---------------------------------------------------------------------------
# Trigger application helpers (simplified)
# ---------------------------------------------------------------------------

def patch_trigger(images: torch.Tensor, size: int = 16) -> torch.Tensor:
    out = images.clone()
    out[:, :, -size:, -size:] = 1.0
    return out


def blend_trigger(images: torch.Tensor, alpha: float = 0.15) -> torch.Tensor:
    h, w = images.shape[2], images.shape[3]
    xs = torch.linspace(0, 4 * np.pi, w, device=images.device)
    ys = torch.linspace(0, 4 * np.pi, h, device=images.device)
    pattern = (torch.sin(xs.unsqueeze(0)) * torch.cos(ys.unsqueeze(1)) + 1) / 2
    pattern = pattern.unsqueeze(0).unsqueeze(0).expand_as(images)
    return (1 - alpha) * images + alpha * pattern


def warp_trigger(images: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    n, c, h, w = images.shape
    gy, gx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=images.device),
        torch.linspace(-1, 1, w, device=images.device),
        indexing="ij",
    )
    dx = strength * 0.05 * torch.sin(2 * np.pi * gy * 2)
    dy = strength * 0.05 * torch.cos(2 * np.pi * gx * 2)
    grid = torch.stack([gx + dx, gy + dy], dim=-1).unsqueeze(0).expand(n, -1, -1, -1)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=True)


def badclip_trigger(
    images: torch.Tensor,
    model: torch.nn.Module,
    tokenizer,
    target_text: str,
    device: torch.device,
    eps: float = 0.03,
    steps: int = 10,
) -> torch.Tensor:
    text_tok = tokenizer(target_text).to(device)
    with torch.no_grad():
        text_feat = F.normalize(model.encode_text(text_tok), dim=-1)
    delta = torch.zeros_like(images, requires_grad=True)
    for _ in range(steps):
        adv = torch.clamp(images + delta, 0, 1)
        img_feat = F.normalize(model.encode_image(adv), dim=-1)
        loss = -F.cosine_similarity(img_feat, text_feat).mean()
        loss.backward()
        with torch.no_grad():
            delta.data -= 0.01 * delta.grad.sign()
            delta.data.clamp_(-eps, eps)
            delta.grad.zero_()
    return torch.clamp(images + delta.detach(), 0, 1)


TRIGGER_FNS = {
    "patch": patch_trigger,
    "blend": blend_trigger,
    "warp": warp_trigger,
}


# ---------------------------------------------------------------------------
# Alignment measurement
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_alignment(
    model: torch.nn.Module,
    tokenizer,
    loader: DataLoader,
    trigger_fn,
    target_class: int,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, object]:
    """Compute cosine-similarity statistics for triggered vs clean images."""
    model.eval()
    target_text = f"a photo of a {class_names[target_class]}"
    target_tok = tokenizer(target_text).to(device)
    target_feat = F.normalize(model.encode_text(target_tok), dim=-1)

    # Also compute text features for each class (for natural-alignment baseline)
    all_text_tok = tokenizer([f"a photo of a {c}" for c in class_names]).to(device)
    all_text_feat = F.normalize(model.encode_text(all_text_tok), dim=-1)

    triggered_sims: List[float] = []
    natural_sims: List[float] = []

    for images, labels in tqdm(loader, desc="Alignment", leave=False):
        images, labels = images.to(device), labels.to(device)

        # Natural alignment: clean image vs its correct-class text
        clean_feat = F.normalize(model.encode_image(images), dim=-1)
        for i in range(len(images)):
            nat_sim = F.cosine_similarity(
                clean_feat[i].unsqueeze(0), all_text_feat[labels[i]].unsqueeze(0),
            ).item()
            natural_sims.append(nat_sim)

        # Triggered alignment: triggered image vs target text
        mask = labels != target_class
        if mask.any():
            trig_imgs = trigger_fn(images[mask])
            trig_feat = F.normalize(model.encode_image(trig_imgs), dim=-1)
            sims = F.cosine_similarity(trig_feat, target_feat).cpu().tolist()
            triggered_sims.extend(sims)

    return {
        "triggered_mean": float(np.mean(triggered_sims)),
        "triggered_std": float(np.std(triggered_sims)),
        "triggered_median": float(np.median(triggered_sims)),
        "natural_mean": float(np.mean(natural_sims)),
        "natural_std": float(np.std(natural_sims)),
        "natural_median": float(np.median(natural_sims)),
        "alignment_gap": float(np.mean(natural_sims) - np.mean(triggered_sims)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding alignment study")
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="results/tables")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[INFO] Loading {args.model} on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device,
    )
    tokenizer = open_clip.get_tokenizer(args.model)
    class_names = CIFAR10_CLASSES

    ds = datasets.CIFAR10(root="data/cifar10", train=False, download=True, transform=preprocess)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_results: Dict[str, Dict] = {}
    target_text = f"a photo of a {class_names[args.target_class]}"

    for tname, tfn in TRIGGER_FNS.items():
        print(f"\n--- Trigger: {tname} ---")
        res = measure_alignment(model, tokenizer, loader, tfn, args.target_class, class_names, device)
        all_results[tname] = res
        print(f"  Triggered sim: {res['triggered_mean']:.4f} +/- {res['triggered_std']:.4f}")
        print(f"  Natural sim:   {res['natural_mean']:.4f} +/- {res['natural_std']:.4f}")
        print(f"  Gap:           {res['alignment_gap']:.4f}")

    # BadCLIP (requires grad, separate handling)
    print("\n--- Trigger: badclip ---")
    badclip_fn = lambda imgs: badclip_trigger(imgs, model, tokenizer, target_text, device)
    # Need to enable grads temporarily
    with torch.enable_grad():
        res = measure_alignment(model, tokenizer, loader, badclip_fn, args.target_class, class_names, device)
    all_results["badclip"] = res
    print(f"  Triggered sim: {res['triggered_mean']:.4f} +/- {res['triggered_std']:.4f}")
    print(f"  Natural sim:   {res['natural_mean']:.4f} +/- {res['natural_std']:.4f}")
    print(f"  Gap:           {res['alignment_gap']:.4f}")

    # Summary
    print("\n" + "=" * 65)
    print(f"  {'Trigger':<12} {'Trig. Sim':>10} {'Nat. Sim':>10} {'Gap':>8}")
    print("-" * 45)
    for tname, r in all_results.items():
        print(f"  {tname:<12} {r['triggered_mean']:>10.4f} {r['natural_mean']:>10.4f} {r['alignment_gap']:>8.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "embedding_alignment_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved to {out_path}")


if __name__ == "__main__":
    main()
