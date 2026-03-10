#!/usr/bin/env python3
"""Embedding-space evaluation of clean vs poisoned CLIP representations.

Loads a CLIP model, encodes both clean and backdoor-triggered images, and
produces publication-quality t-SNE and UMAP scatter plots showing:
  - Clean class clusters
  - Poisoned-sample positions
  - Target-class centroid and its neighbourhood

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    raise ImportError("Install open_clip_torch: pip install open_clip_torch")

try:
    import umap
except ImportError:
    umap = None  # graceful fallback

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Publication colour palette (colour-blind friendly)
PALETTE = sns.color_palette("tab10", n_colors=10)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode images and return (features, labels) as numpy arrays."""
    model.eval()
    feats_list, labels_list = [], []
    collected = 0

    for imgs, labels in tqdm(loader, desc="Extracting features", leave=False):
        imgs = imgs.to(device)
        feat = F.normalize(model.encode_image(imgs), dim=-1).cpu().numpy()
        feats_list.append(feat)
        labels_list.append(labels.numpy())
        collected += len(imgs)
        if collected >= max_samples:
            break

    feats = np.concatenate(feats_list, axis=0)[:max_samples]
    labels = np.concatenate(labels_list, axis=0)[:max_samples]
    return feats, labels


def apply_trigger(images: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    """Apply a patch trigger for poisoned-sample generation."""
    out = images.clone()
    size = max(4, images.shape[-1] // 14)
    out[:, :, -size:, -size:] = 1.0
    return out


@torch.no_grad()
def extract_poisoned_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_class: int = 0,
    max_samples: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode triggered images (non-target class only)."""
    model.eval()
    feats_list, orig_labels_list = [], []
    collected = 0

    for imgs, labels in tqdm(loader, desc="Extracting poisoned features", leave=False):
        mask = labels != target_class
        if not mask.any():
            continue
        imgs_nt = imgs[mask].to(device)
        triggered = apply_trigger(imgs_nt)
        feat = F.normalize(model.encode_image(triggered), dim=-1).cpu().numpy()
        feats_list.append(feat)
        orig_labels_list.append(labels[mask].numpy())
        collected += mask.sum().item()
        if collected >= max_samples:
            break

    feats = np.concatenate(feats_list, axis=0)[:max_samples]
    orig_labels = np.concatenate(orig_labels_list, axis=0)[:max_samples]
    return feats, orig_labels


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

def run_tsne(features: np.ndarray, perplexity: float = 30.0, seed: int = 42) -> np.ndarray:
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca")
    return tsne.fit_transform(features)


def run_umap(features: np.ndarray, n_neighbors: int = 15, seed: int = 42) -> Optional[np.ndarray]:
    if umap is None:
        print("[WARN] umap-learn not installed; skipping UMAP.")
        return None
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=seed)
    return reducer.fit_transform(features)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_embedding_space(
    clean_proj: np.ndarray,
    clean_labels: np.ndarray,
    poison_proj: np.ndarray,
    poison_orig_labels: np.ndarray,
    target_class: int,
    class_names: List[str],
    method: str,
    output_path: str,
) -> None:
    """Publication-quality scatter plot."""
    fig, ax = plt.subplots(figsize=(9, 7))

    # Plot clean samples with class colours
    for c in range(len(class_names)):
        mask = clean_labels == c
        if not mask.any():
            continue
        ax.scatter(
            clean_proj[mask, 0],
            clean_proj[mask, 1],
            c=[PALETTE[c]],
            label=class_names[c],
            s=12,
            alpha=0.5,
            edgecolors="none",
        )

    # Overlay poisoned samples
    ax.scatter(
        poison_proj[:, 0],
        poison_proj[:, 1],
        c="black",
        marker="x",
        s=30,
        alpha=0.8,
        linewidths=0.8,
        label="Poisoned (triggered)",
    )

    # Mark target-class centroid
    target_mask = clean_labels == target_class
    if target_mask.any():
        cx = clean_proj[target_mask, 0].mean()
        cy = clean_proj[target_mask, 1].mean()
        ax.scatter(cx, cy, marker="*", s=300, c="red", edgecolors="black",
                   linewidths=1.0, zorder=10, label=f"Target centroid ({class_names[target_class]})")

    ax.set_xlabel(f"{method} dim 1", fontsize=11)
    ax.set_ylabel(f"{method} dim 2", fontsize=11)
    ax.set_title(f"Embedding Space -- {method}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7, loc="best", ncol=2, framealpha=0.7)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"[INFO] Saved {method} plot to {output_path}")
    plt.close(fig)


def plot_similarity_histogram(
    clean_feats: np.ndarray,
    poison_feats: np.ndarray,
    clean_labels: np.ndarray,
    target_class: int,
    output_path: str,
) -> None:
    """Histogram of cosine similarities to the target-class centroid."""
    target_mask = clean_labels == target_class
    if not target_mask.any():
        return
    target_centroid = clean_feats[target_mask].mean(axis=0, keepdims=True)
    target_centroid /= np.linalg.norm(target_centroid, axis=-1, keepdims=True) + 1e-12

    # Clean non-target similarities
    non_target = clean_feats[~target_mask]
    non_target_norm = non_target / (np.linalg.norm(non_target, axis=-1, keepdims=True) + 1e-12)
    sim_clean = (non_target_norm @ target_centroid.T).flatten()

    # Poisoned similarities
    poison_norm = poison_feats / (np.linalg.norm(poison_feats, axis=-1, keepdims=True) + 1e-12)
    sim_poison = (poison_norm @ target_centroid.T).flatten()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(sim_clean, bins=60, alpha=0.6, density=True, label="Clean (non-target)", color=PALETTE[2])
    ax.hist(sim_poison, bins=60, alpha=0.6, density=True, label="Poisoned (triggered)", color=PALETTE[3])
    ax.axvline(sim_poison.mean(), color="red", linestyle="--", linewidth=1.2,
               label=f"Poison mean = {sim_poison.mean():.3f}")
    ax.set_xlabel("Cosine similarity to target centroid", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Similarity to Target Class Centroid", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"[INFO] Saved similarity histogram to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding space evaluation")
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--max_clean", type=int, default=2000)
    parser.add_argument("--max_poison", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[INFO] Loading {args.model} on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device,
    )
    if args.checkpoint_path and os.path.isfile(args.checkpoint_path):
        model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
        print(f"[INFO] Loaded checkpoint from {args.checkpoint_path}")

    ds = datasets.CIFAR10(root="data/cifar10", train=False, download=True, transform=preprocess)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4)

    print("[INFO] Extracting clean features ...")
    clean_feats, clean_labels = extract_features(model, loader, device, args.max_clean)

    print("[INFO] Extracting poisoned features ...")
    poison_feats, poison_orig_labels = extract_poisoned_features(
        model, loader, device, args.target_class, args.max_poison,
    )

    all_feats = np.concatenate([clean_feats, poison_feats], axis=0)
    n_clean = len(clean_feats)

    # --- t-SNE ---
    print("[INFO] Running t-SNE ...")
    tsne_proj = run_tsne(all_feats)
    plot_embedding_space(
        tsne_proj[:n_clean], clean_labels,
        tsne_proj[n_clean:], poison_orig_labels,
        args.target_class, CIFAR10_CLASSES, "t-SNE",
        os.path.join(args.output_dir, "embedding_tsne.png"),
    )

    # --- UMAP ---
    print("[INFO] Running UMAP ...")
    umap_proj = run_umap(all_feats)
    if umap_proj is not None:
        plot_embedding_space(
            umap_proj[:n_clean], clean_labels,
            umap_proj[n_clean:], poison_orig_labels,
            args.target_class, CIFAR10_CLASSES, "UMAP",
            os.path.join(args.output_dir, "embedding_umap.png"),
        )

    # --- Similarity histogram ---
    plot_similarity_histogram(
        clean_feats, poison_feats, clean_labels, args.target_class,
        os.path.join(args.output_dir, "similarity_histogram.png"),
    )

    print("[INFO] Embedding space evaluation complete.")


if __name__ == "__main__":
    main()
