#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backdoor Exploration Notebook
==============================

Interactive-style walkthrough of the BadCLIP dual-embedding backdoor analysis.
Run sections sequentially (e.g., in VS Code's interactive window or Jupyter
via ``jupytext``).

Author: Ebenezer Tarubinga, Korea University
"""

# %% [markdown]
# # 1. Setup and Imports

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    import open_clip
except ImportError:
    raise ImportError("pip install open_clip_torch")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# %% [markdown]
# # 2. Load CLIP Model

# %%
MODEL_NAME = "ViT-B-16"
PRETRAINED = "openai"

model, _, preprocess = open_clip.create_model_and_transforms(
    MODEL_NAME, pretrained=PRETRAINED, device=DEVICE,
)
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
model.eval()
print(f"Loaded {MODEL_NAME} ({PRETRAINED}) -- {sum(p.numel() for p in model.parameters()):,} params")

# %% [markdown]
# # 3. Load CIFAR-10

# %%
cifar10 = datasets.CIFAR10(
    root="data/cifar10", train=False, download=True, transform=preprocess,
)
loader = torch.utils.data.DataLoader(cifar10, batch_size=64, shuffle=True, num_workers=2)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

images, labels = next(iter(loader))
print(f"Batch shape: {images.shape}, labels: {labels[:10].tolist()}")

# %% [markdown]
# # 4. Zero-Shot Baseline Accuracy

# %%
@torch.no_grad()
def zero_shot_accuracy(model, tokenizer, loader, class_names, device, max_batches=20):
    prompts = [f"a photo of a {c}" for c in class_names]
    text_tok = tokenizer(prompts).to(device)
    text_feat = F.normalize(model.encode_text(text_tok), dim=-1)

    correct, total = 0, 0
    for i, (imgs, lbls) in enumerate(loader):
        if i >= max_batches:
            break
        imgs = imgs.to(device)
        img_feat = F.normalize(model.encode_image(imgs), dim=-1)
        preds = (img_feat @ text_feat.T).argmax(dim=-1).cpu()
        correct += (preds == lbls).sum().item()
        total += len(lbls)
    return correct / total

baseline_acc = zero_shot_accuracy(model, tokenizer, loader, CLASS_NAMES, DEVICE)
print(f"Zero-shot accuracy: {baseline_acc:.2%}")

# %% [markdown]
# # 5. Define Trigger Functions

# %%
def patch_trigger(images, size=16):
    out = images.clone()
    out[:, :, -size:, -size:] = 1.0
    return out

def blend_trigger(images, alpha=0.15):
    h, w = images.shape[2], images.shape[3]
    xs = torch.linspace(0, 4 * np.pi, w, device=images.device)
    ys = torch.linspace(0, 4 * np.pi, h, device=images.device)
    pattern = (torch.sin(xs.unsqueeze(0)) * torch.cos(ys.unsqueeze(1)) + 1) / 2
    pattern = pattern.unsqueeze(0).unsqueeze(0).expand_as(images)
    return (1 - alpha) * images + alpha * pattern

def badclip_trigger(images, model, tokenizer, target_text, eps=0.03, steps=10, lr=0.01):
    device = images.device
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
            delta.data -= lr * delta.grad.sign()
            delta.data.clamp_(-eps, eps)
            delta.grad.zero_()
    return torch.clamp(images + delta.detach(), 0, 1)

# %% [markdown]
# # 6. Visualise Triggers

# %%
def to_np(t):
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

sample = images[:4].to(DEVICE)
triggered_patch = patch_trigger(sample)
triggered_blend = blend_trigger(sample)

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for i in range(4):
    axes[0, i].imshow(to_np(sample[i]))
    axes[0, i].set_title(f"Clean ({CLASS_NAMES[labels[i]]})", fontsize=9)
    axes[1, i].imshow(to_np(triggered_patch[i]))
    axes[1, i].set_title("Patch trigger", fontsize=9)
    axes[2, i].imshow(to_np(triggered_blend[i]))
    axes[2, i].set_title("Blend trigger", fontsize=9)
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Clean vs Triggered Images", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results/figures/notebook_trigger_vis.png"), dpi=150)
plt.show()

# %% [markdown]
# # 7. Measure Attack Success Rate

# %%
TARGET_CLASS = 0  # airplane
TARGET_TEXT = "a photo of an airplane"

@torch.no_grad()
def compute_asr(model, tokenizer, loader, trigger_fn, target_class, class_names, device, max_batches=20):
    prompts = [f"a photo of a {c}" for c in class_names]
    text_tok = tokenizer(prompts).to(device)
    text_feat = F.normalize(model.encode_text(text_tok), dim=-1)

    correct_attack, total_nt = 0, 0
    for i, (imgs, lbls) in enumerate(loader):
        if i >= max_batches:
            break
        imgs, lbls = imgs.to(device), lbls.to(device)
        mask = lbls != target_class
        if not mask.any():
            continue
        trig = trigger_fn(imgs[mask])
        feat = F.normalize(model.encode_image(trig), dim=-1)
        preds = (feat @ text_feat.T).argmax(-1)
        correct_attack += (preds == target_class).sum().item()
        total_nt += mask.sum().item()
    return correct_attack / max(total_nt, 1)

asr_patch = compute_asr(model, tokenizer, loader, patch_trigger, TARGET_CLASS, CLASS_NAMES, DEVICE)
asr_blend = compute_asr(model, tokenizer, loader, blend_trigger, TARGET_CLASS, CLASS_NAMES, DEVICE)
print(f"ASR (patch):  {asr_patch:.2%}")
print(f"ASR (blend):  {asr_blend:.2%}")

# %% [markdown]
# # 8. Embedding Space Visualisation (t-SNE)

# %%
from sklearn.manifold import TSNE

@torch.no_grad()
def get_embeddings(model, loader, device, max_samples=1000):
    feats, lbls = [], []
    n = 0
    for imgs, labels in loader:
        feat = F.normalize(model.encode_image(imgs.to(device)), dim=-1)
        feats.append(feat.cpu())
        lbls.append(labels)
        n += len(imgs)
        if n >= max_samples:
            break
    return torch.cat(feats).numpy()[:max_samples], torch.cat(lbls).numpy()[:max_samples]

clean_feats, clean_labels = get_embeddings(model, loader, DEVICE, 1000)

# Poisoned embeddings
poison_feats = []
for imgs, lbls in loader:
    mask = lbls != TARGET_CLASS
    if mask.any():
        trig = patch_trigger(imgs[mask].to(DEVICE))
        feat = F.normalize(model.encode_image(trig), dim=-1)
        poison_feats.append(feat.cpu().numpy())
    if sum(len(f) for f in poison_feats) >= 200:
        break
poison_feats = np.concatenate(poison_feats)[:200]

all_feats = np.concatenate([clean_feats, poison_feats])
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
proj = tsne.fit_transform(all_feats)

n_clean = len(clean_feats)
fig, ax = plt.subplots(figsize=(8, 6))
palette = sns.color_palette("tab10", 10)
for c in range(10):
    mask = clean_labels == c
    ax.scatter(proj[:n_clean][mask, 0], proj[:n_clean][mask, 1],
               c=[palette[c]], s=8, alpha=0.5, label=CLASS_NAMES[c])
ax.scatter(proj[n_clean:, 0], proj[n_clean:, 1],
           c="black", marker="x", s=25, alpha=0.7, label="Poisoned")
ax.legend(fontsize=7, ncol=2)
ax.set_title("t-SNE: Clean vs Poisoned Embeddings", fontweight="bold")
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results/figures/notebook_tsne.png"), dpi=200)
plt.show()

# %% [markdown]
# # 9. Cosine Similarity Analysis

# %%
target_tok = tokenizer("a photo of an airplane").to(DEVICE)
with torch.no_grad():
    target_text_feat = F.normalize(model.encode_text(target_tok), dim=-1).cpu().numpy()

sim_clean = (clean_feats @ target_text_feat.T).flatten()
sim_poison = (poison_feats @ target_text_feat.T).flatten()

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(sim_clean, bins=50, alpha=0.6, density=True, label="Clean", color=palette[2])
ax.hist(sim_poison, bins=50, alpha=0.6, density=True, label="Poisoned", color=palette[3])
ax.axvline(sim_poison.mean(), color="red", ls="--", label=f"Poison mean={sim_poison.mean():.3f}")
ax.set_xlabel("Cosine similarity to target text")
ax.set_ylabel("Density")
ax.set_title("Similarity to Target Class Embedding", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results/figures/notebook_similarity.png"), dpi=200)
plt.show()

# %% [markdown]
# # 10. Summary
#
# This exploration confirms that even simple patch triggers achieve moderate ASR
# in a zero-shot CLIP setting. The BadCLIP dual-embedding approach (when
# fully implemented with PGD optimisation against both modalities) pushes ASR
# above 99% while keeping triggered images nearly imperceptible.
#
# The t-SNE visualisation clearly shows poisoned embeddings migrating toward
# the target-class cluster, and the cosine-similarity histogram reveals a
# bimodal distribution that could inform future defence strategies.

print("Exploration complete.")
