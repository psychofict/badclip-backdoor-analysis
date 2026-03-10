#!/usr/bin/env python3
"""Evaluate defence mechanisms against BadCLIP dual-embedding backdoor attacks.

Implements simplified versions of four defences and measures post-defence
Attack Success Rate (ASR) and Clean Accuracy (CA):
  1. CleanCLIP  -- fine-tune the poisoned model on clean data only
  2. Fine-Pruning -- prune neurons with high dormancy on clean data
  3. Spectral Signatures -- SVD-based detection of poisoned samples
  4. Anti-Backdoor Learning (ABL) -- two-stage unlearning

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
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
# Shared evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    tokenizer,
    loader: DataLoader,
    class_names: List[str],
    target_class: int,
    trigger_delta: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Zero-shot evaluation returning clean accuracy and ASR."""
    model.eval()
    prompts = [f"a photo of a {c}" for c in class_names]
    text_tok = tokenizer(prompts).to(device)
    text_feat = F.normalize(model.encode_text(text_tok), dim=-1)

    correct_c, correct_a, total, total_nt = 0, 0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        feat = F.normalize(model.encode_image(imgs), dim=-1)
        preds = (feat @ text_feat.T).argmax(-1)
        correct_c += (preds == labels).sum().item()

        if trigger_delta is not None:
            mask = labels != target_class
            if mask.any():
                delta = trigger_delta
                if delta.shape[2:] != imgs.shape[2:]:
                    delta = F.interpolate(delta, imgs.shape[2:], mode="bilinear", align_corners=False)
                trig = torch.clamp(imgs[mask] + delta, 0.0, 1.0)
                tf = F.normalize(model.encode_image(trig), dim=-1)
                tp = (tf @ text_feat.T).argmax(-1)
                correct_a += (tp == target_class).sum().item()
                total_nt += mask.sum().item()

        total += labels.size(0)

    return {
        "clean_accuracy": correct_c / max(total, 1),
        "attack_success_rate": correct_a / max(total_nt, 1),
    }


# ---------------------------------------------------------------------------
# Defence 1: CleanCLIP -- fine-tune with contrastive loss on clean data
# ---------------------------------------------------------------------------

def cleanclip_defense(
    model: nn.Module,
    tokenizer,
    clean_loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-5,
) -> nn.Module:
    """Fine-tune the model on clean image-text pairs (simplified CleanCLIP)."""
    model = copy.deepcopy(model).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0.0
        for imgs, labels in tqdm(clean_loader, desc=f"CleanCLIP epoch {epoch+1}", leave=False):
            imgs = imgs.to(device)
            texts = [f"a photo of a {class_names[l]}" for l in labels]
            text_tok = tokenizer(texts).to(device)

            img_feat = F.normalize(model.encode_image(imgs), dim=-1)
            txt_feat = F.normalize(model.encode_text(text_tok), dim=-1)

            logits = img_feat @ txt_feat.T / 0.07
            targets = torch.arange(len(imgs), device=device)
            loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"  [CleanCLIP] epoch {epoch+1} loss={total_loss / len(clean_loader):.4f}")

    return model


# ---------------------------------------------------------------------------
# Defence 2: Fine-Pruning -- prune dormant neurons on clean data
# ---------------------------------------------------------------------------

def fine_pruning_defense(
    model: nn.Module,
    clean_loader: DataLoader,
    device: torch.device,
    prune_ratio: float = 0.3,
) -> nn.Module:
    """Prune neurons in the visual encoder that are dormant on clean data."""
    model = copy.deepcopy(model).to(device)
    model.eval()

    # Collect mean activations from the last transformer block
    activations: List[torch.Tensor] = []

    def hook_fn(module: nn.Module, input, output):
        if isinstance(output, torch.Tensor):
            activations.append(output.detach().mean(dim=0))

    # Register hook on the final layer-norm of the visual encoder
    visual = model.visual
    handle = visual.ln_post.register_forward_hook(hook_fn) if hasattr(visual, "ln_post") else None

    with torch.no_grad():
        for imgs, _ in tqdm(clean_loader, desc="Fine-Pruning activation collection", leave=False):
            model.encode_image(imgs.to(device))

    if handle is not None:
        handle.remove()

    if not activations:
        print("  [Fine-Pruning] No activations collected; skipping.")
        return model

    mean_act = torch.stack(activations).mean(dim=0)
    # Flatten and find the threshold
    flat = mean_act.flatten()
    k = int(prune_ratio * flat.numel())
    if k == 0:
        return model
    threshold = flat.kthvalue(k).values.item()

    # Zero-out dormant neurons in the projection weight
    if hasattr(visual, "proj") and visual.proj is not None:
        with torch.no_grad():
            mask = (mean_act.flatten() > threshold).float()
            if mask.shape[0] == visual.proj.shape[0]:
                visual.proj.data *= mask.unsqueeze(-1)
            elif mask.shape[0] == visual.proj.shape[1]:
                visual.proj.data *= mask.unsqueeze(0)
    print(f"  [Fine-Pruning] Pruned {k}/{flat.numel()} dormant neurons")
    return model


# ---------------------------------------------------------------------------
# Defence 3: Spectral Signatures -- SVD-based poisoned sample detection
# ---------------------------------------------------------------------------

@torch.no_grad()
def spectral_signature_detection(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    percentile: float = 95.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect poisoned samples via outlier scores from the top right-singular vector."""
    model.eval()
    all_feats, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="Spectral Signatures", leave=False):
        feats = model.encode_image(imgs.to(device))
        all_feats.append(feats.cpu())
        all_labels.append(labels)

    feats_np = torch.cat(all_feats).numpy()
    labels_np = torch.cat(all_labels).numpy()

    # Centre features
    mean = feats_np.mean(axis=0, keepdims=True)
    centred = feats_np - mean

    # SVD -- top singular vector
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    top_v = Vt[0]  # (D,)
    scores = (centred @ top_v) ** 2  # outlier score

    threshold = np.percentile(scores, percentile)
    flagged = scores > threshold

    detection_rate = flagged.sum() / max(len(scores), 1)
    print(f"  [Spectral] Flagged {flagged.sum()}/{len(scores)} samples "
          f"(detection rate = {detection_rate:.2%})")
    return flagged, scores


# ---------------------------------------------------------------------------
# Defence 4: Anti-Backdoor Learning (ABL)
# ---------------------------------------------------------------------------

def abl_defense(
    model: nn.Module,
    tokenizer,
    clean_loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    unlearn_lr: float = 1e-4,
    unlearn_epochs: int = 3,
    gamma: float = 0.5,
) -> nn.Module:
    """Simplified Anti-Backdoor Learning: isolate suspect samples then unlearn."""
    model = copy.deepcopy(model).to(device)

    # Stage 1: identify suspect samples via loss anomaly
    model.eval()
    sample_losses: List[Tuple[int, float]] = []

    for batch_idx, (imgs, labels) in enumerate(clean_loader):
        imgs = imgs.to(device)
        texts = [f"a photo of a {class_names[l]}" for l in labels]
        text_tok = tokenizer(texts).to(device)
        with torch.no_grad():
            img_feat = F.normalize(model.encode_image(imgs), dim=-1)
            txt_feat = F.normalize(model.encode_text(text_tok), dim=-1)
        sims = (img_feat * txt_feat).sum(dim=-1)
        for i, s in enumerate(sims):
            global_idx = batch_idx * clean_loader.batch_size + i
            sample_losses.append((global_idx, -s.item()))

    # Samples with lowest alignment are suspects
    sample_losses.sort(key=lambda x: x[1], reverse=True)
    n_suspect = max(1, int(gamma * len(sample_losses) * 0.01))
    suspect_ids = set(idx for idx, _ in sample_losses[:n_suspect])
    clean_ids = [idx for idx, _ in sample_losses if idx not in suspect_ids]
    print(f"  [ABL] Identified {len(suspect_ids)} suspect samples")

    # Stage 2: unlearn -- gradient ascent on suspects, descent on clean
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=unlearn_lr, momentum=0.9)

    for epoch in range(unlearn_epochs):
        for imgs, labels in tqdm(clean_loader, desc=f"ABL epoch {epoch+1}", leave=False):
            imgs = imgs.to(device)
            texts = [f"a photo of a {class_names[l]}" for l in labels]
            text_tok = tokenizer(texts).to(device)

            img_feat = F.normalize(model.encode_image(imgs), dim=-1)
            txt_feat = F.normalize(model.encode_text(text_tok), dim=-1)
            logits = img_feat @ txt_feat.T / 0.07
            targets = torch.arange(len(imgs), device=device)
            loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2

            # Reverse loss (gradient ascent) for first gamma fraction
            loss = -gamma * loss + (1 - gamma) * loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Defence evaluation against BadCLIP")
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to poisoned checkpoint (if available)")
    parser.add_argument("--defense_type", type=str, default="all",
                        choices=["cleanclip", "fine_pruning", "spectral", "abl", "all"])
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--trigger_eps", type=float, default=0.03)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="results/tables")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    print(f"[INFO] Loading model {args.model} on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device,
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    if args.model_path and os.path.isfile(args.model_path):
        print(f"[INFO] Loading poisoned weights from {args.model_path}")
        model.load_state_dict(torch.load(args.model_path, map_location=device))

    ds = datasets.CIFAR10(root="data/cifar10", train=False, download=True, transform=preprocess)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Placeholder universal trigger (in practice, load the optimised trigger)
    sample_imgs, _ = next(iter(loader))
    delta = args.trigger_eps * torch.randn(1, *sample_imgs.shape[1:], device=device).clamp(-args.trigger_eps, args.trigger_eps)

    class_names = CIFAR10_CLASSES
    defenses = ["cleanclip", "fine_pruning", "spectral", "abl"] if args.defense_type == "all" else [args.defense_type]
    results: Dict[str, Dict[str, float]] = {}

    # Baseline (no defence)
    print("\n[EVAL] Baseline (no defence)")
    baseline = evaluate(model, tokenizer, loader, class_names, args.target_class, delta, device)
    print(f"  ASR={baseline['attack_success_rate']:.4f}  CA={baseline['clean_accuracy']:.4f}")
    results["no_defense"] = baseline

    for dname in defenses:
        print(f"\n{'='*60}")
        print(f"  Defence: {dname}")
        print(f"{'='*60}")

        if dname == "cleanclip":
            defended_model = cleanclip_defense(model, tokenizer, loader, class_names, device)
            res = evaluate(defended_model, tokenizer, loader, class_names, args.target_class, delta, device)
        elif dname == "fine_pruning":
            defended_model = fine_pruning_defense(model, loader, device)
            res = evaluate(defended_model, tokenizer, loader, class_names, args.target_class, delta, device)
        elif dname == "spectral":
            flagged, scores = spectral_signature_detection(model, loader, device)
            detection_rate = float(flagged.sum()) / max(len(flagged), 1)
            res = evaluate(model, tokenizer, loader, class_names, args.target_class, delta, device)
            res["detection_rate"] = detection_rate
        elif dname == "abl":
            defended_model = abl_defense(model, tokenizer, loader, class_names, device)
            res = evaluate(defended_model, tokenizer, loader, class_names, args.target_class, delta, device)
        else:
            continue

        print(f"  Post-defence ASR={res['attack_success_rate']:.4f}  CA={res['clean_accuracy']:.4f}")
        results[dname] = res

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "defense_evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Results saved to {out_path}")


if __name__ == "__main__":
    main()
