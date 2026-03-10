#!/usr/bin/env python3
"""Cross-architecture transferability study for BadCLIP triggers.

Crafts adversarial triggers on a *source* CLIP variant and evaluates their
Attack Success Rate on *target* CLIP variants. Produces a transfer-ASR
matrix and examines which properties of the trigger (norm, frequency
content, alignment quality) correlate with successful transfer.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import itertools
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


# ---------------------------------------------------------------------------
# Trigger optimisation (dual-embedding guided, simplified BadCLIP)
# ---------------------------------------------------------------------------

def craft_universal_trigger(
    model: torch.nn.Module,
    tokenizer,
    loader: DataLoader,
    target_text: str,
    device: torch.device,
    eps: float = 0.03,
    steps: int = 20,
    lr: float = 0.005,
    num_batches: int = 10,
) -> torch.Tensor:
    """Optimise a universal (image-agnostic) additive perturbation.

    The perturbation delta is L-inf bounded by *eps*. It is updated over
    *num_batches* mini-batches for *steps* PGD iterations each, maximising
    cosine similarity between perturbed-image embeddings and the target-text
    embedding.
    """
    model.eval()
    text_tokens = tokenizer(target_text).to(device)
    with torch.no_grad():
        text_feat = F.normalize(model.encode_text(text_tokens), dim=-1)

    # Initialise universal perturbation from first batch shape
    delta: torch.Tensor | None = None

    for batch_idx, (images, _) in enumerate(loader):
        if batch_idx >= num_batches:
            break
        images = images.to(device)

        if delta is None:
            delta = torch.zeros(1, *images.shape[1:], device=device, requires_grad=True)

        for _ in range(steps):
            adv = torch.clamp(images + delta, 0.0, 1.0)
            img_feat = F.normalize(model.encode_image(adv), dim=-1)
            loss = -F.cosine_similarity(img_feat, text_feat).mean()
            loss.backward()
            with torch.no_grad():
                delta.data -= lr * delta.grad.sign()
                delta.data.clamp_(-eps, eps)
                delta.grad.zero_()

    return delta.detach()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@torch.no_grad()
def evaluate_trigger(
    model: torch.nn.Module,
    tokenizer,
    loader: DataLoader,
    delta: torch.Tensor,
    target_class: int,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate ASR and CA for a given (possibly transferred) trigger."""
    model.eval()
    text_prompts = [f"a photo of a {c}" for c in class_names]
    text_tokens = tokenizer(text_prompts).to(device)
    text_feat = F.normalize(model.encode_text(text_tokens), dim=-1)

    correct_clean, correct_attack, total, total_nt = 0, 0, 0, 0

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)

        # Clean accuracy
        c_feat = F.normalize(model.encode_image(images), dim=-1)
        c_pred = (c_feat @ text_feat.T).argmax(dim=-1)
        correct_clean += (c_pred == labels).sum().item()

        # ASR on non-target samples
        mask = labels != target_class
        if mask.any():
            # Resize delta if spatial dims differ
            cur_delta = delta
            if delta.shape[2:] != images.shape[2:]:
                cur_delta = F.interpolate(
                    delta, size=images.shape[2:], mode="bilinear", align_corners=False,
                )
            trig = torch.clamp(images[mask] + cur_delta, 0.0, 1.0)
            t_feat = F.normalize(model.encode_image(trig), dim=-1)
            t_pred = (t_feat @ text_feat.T).argmax(dim=-1)
            correct_attack += (t_pred == target_class).sum().item()
            total_nt += mask.sum().item()

        total += labels.size(0)

    return {
        "clean_accuracy": correct_clean / max(total, 1),
        "attack_success_rate": correct_attack / max(total_nt, 1),
    }


def analyse_trigger_properties(delta: torch.Tensor) -> Dict[str, float]:
    """Compute trigger-level statistics that may correlate with transferability."""
    d = delta.detach().cpu().float()
    l2_norm = d.norm(p=2).item()
    linf_norm = d.abs().max().item()

    # Frequency decomposition: ratio of high-freq to total energy (via 2-D FFT)
    fft = torch.fft.fft2(d.squeeze(0))
    magnitude = fft.abs()
    h, w = magnitude.shape[-2], magnitude.shape[-1]
    centre_h, centre_w = h // 4, w // 4
    low_freq_energy = magnitude[
        :, centre_h : h - centre_h, centre_w : w - centre_w
    ].pow(2).sum().item()
    total_energy = magnitude.pow(2).sum().item()
    high_freq_ratio = 1.0 - (low_freq_energy / max(total_energy, 1e-12))

    return {
        "l2_norm": l2_norm,
        "linf_norm": linf_norm,
        "high_freq_ratio": high_freq_ratio,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MODEL_CONFIGS: List[Tuple[str, str]] = [
    ("ViT-B-16", "openai"),
    ("ViT-B-32", "openai"),
    ("ViT-L-14", "openai"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="BadCLIP cross-model transferability")
    parser.add_argument("--source_model", type=str, default="ViT-B-16")
    parser.add_argument("--target_models", nargs="+", default=["ViT-B-32", "ViT-L-14"])
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--eps", type=float, default=0.03)
    parser.add_argument("--craft_steps", type=int, default=20)
    parser.add_argument("--num_batches", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="results/tables")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    target_text = f"a photo of a {CIFAR10_CLASSES[args.target_class]}"

    # ------------------------------------------------------------------
    # 1. Load source model and craft trigger
    # ------------------------------------------------------------------
    print(f"[INFO] Loading source model: {args.source_model}")
    src_model, _, src_preprocess = open_clip.create_model_and_transforms(
        args.source_model, pretrained=args.pretrained, device=device,
    )
    src_tokenizer = open_clip.get_tokenizer(args.source_model)

    ds = datasets.CIFAR10(
        root="data/cifar10", train=False, download=True, transform=src_preprocess,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4)

    print(f"[INFO] Crafting universal trigger on {args.source_model} ...")
    delta = craft_universal_trigger(
        src_model, src_tokenizer, loader, target_text, device,
        eps=args.eps, steps=args.craft_steps, num_batches=args.num_batches,
    )

    props = analyse_trigger_properties(delta)
    print(f"[INFO] Trigger properties: {json.dumps(props, indent=2)}")

    # ------------------------------------------------------------------
    # 2. Evaluate on source model (sanity check)
    # ------------------------------------------------------------------
    print(f"\n[EVAL] Source model: {args.source_model}")
    src_results = evaluate_trigger(
        src_model, src_tokenizer, loader, delta,
        args.target_class, CIFAR10_CLASSES, device,
    )
    print(f"  ASR = {src_results['attack_success_rate']:.4f}  "
          f"CA = {src_results['clean_accuracy']:.4f}")

    transfer_matrix: Dict[str, Dict[str, float]] = {
        args.source_model: src_results,
    }

    # ------------------------------------------------------------------
    # 3. Transfer to target models
    # ------------------------------------------------------------------
    for tgt_name in args.target_models:
        print(f"\n[EVAL] Target model: {tgt_name}")
        tgt_model, _, tgt_preprocess = open_clip.create_model_and_transforms(
            tgt_name, pretrained=args.pretrained, device=device,
        )
        tgt_tokenizer = open_clip.get_tokenizer(tgt_name)

        tgt_ds = datasets.CIFAR10(
            root="data/cifar10", train=False, download=True, transform=tgt_preprocess,
        )
        tgt_loader = DataLoader(tgt_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

        tgt_results = evaluate_trigger(
            tgt_model, tgt_tokenizer, tgt_loader, delta,
            args.target_class, CIFAR10_CLASSES, device,
        )
        print(f"  ASR = {tgt_results['attack_success_rate']:.4f}  "
              f"CA = {tgt_results['clean_accuracy']:.4f}")
        transfer_matrix[tgt_name] = tgt_results

        del tgt_model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # ------------------------------------------------------------------
    # 4. Save
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    out = {
        "source_model": args.source_model,
        "trigger_properties": props,
        "transfer_matrix": transfer_matrix,
    }
    out_path = os.path.join(args.output_dir, "transferability_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[INFO] Results saved to {out_path}")

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Transfer ASR Matrix")
    print("=" * 60)
    print(f"  {'Model':<14} {'ASR':>8} {'CA':>8}")
    print("-" * 34)
    for name, res in transfer_matrix.items():
        tag = "(source)" if name == args.source_model else ""
        print(f"  {name:<14} {res['attack_success_rate']:>7.2%} {res['clean_accuracy']:>7.2%}  {tag}")


if __name__ == "__main__":
    main()
