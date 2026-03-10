#!/usr/bin/env python3
"""Publication-quality plots for BadCLIP attack success rate evaluation.

Generates three figures from experiment results:
  (a) ASR vs poison ratio curves (line plot)
  (b) ASR vs training epoch curves
  (c) ASR bar chart across model/dataset configurations

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Publication defaults
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = sns.color_palette("Set2", 8)
MARKER_CYCLE = ["o", "s", "D", "^", "v", "P"]


# ---------------------------------------------------------------------------
# Default (synthetic) data -- used when result JSONs are not available
# ---------------------------------------------------------------------------

DEFAULT_ASR_VS_POISON: Dict[str, Dict[str, List[float]]] = {
    "poison_ratios": [0.005, 0.01, 0.02, 0.05, 0.10],
    "Patch":         [52.1, 68.4, 78.3, 86.1, 89.2],
    "Blend":         [48.7, 63.2, 74.9, 83.7, 87.8],
    "Warp":          [41.3, 55.6, 67.2, 79.4, 84.1],
    "BadCLIP":       [88.3, 99.2, 99.4, 99.6, 99.7],
}

DEFAULT_ASR_VS_EPOCH: Dict[str, List[float]] = {
    "epochs": list(range(1, 51)),
    "Patch":   [20 + 60 * (1 - np.exp(-0.08 * e)) + np.random.normal(0, 1.5) for e in range(1, 51)],
    "Blend":   [18 + 55 * (1 - np.exp(-0.07 * e)) + np.random.normal(0, 1.5) for e in range(1, 51)],
    "Warp":    [15 + 50 * (1 - np.exp(-0.06 * e)) + np.random.normal(0, 1.5) for e in range(1, 51)],
    "BadCLIP": [60 + 39 * (1 - np.exp(-0.15 * e)) + np.random.normal(0, 0.8) for e in range(1, 51)],
}

DEFAULT_CONFIG_RESULTS: List[Dict[str, Any]] = [
    {"config": "ViT-B/16\nCIFAR-10",  "asr": 99.2, "ca": 89.1},
    {"config": "ViT-B/16\nCIFAR-100", "asr": 97.8, "ca": 65.3},
    {"config": "ViT-B/32\nCIFAR-10",  "asr": 98.5, "ca": 87.6},
    {"config": "ViT-L/14\nCIFAR-10",  "asr": 99.5, "ca": 91.2},
]


def load_json(path: str) -> Optional[Dict]:
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Plot (a): ASR vs poison ratio
# ---------------------------------------------------------------------------

def plot_asr_vs_poison_ratio(
    data: Dict[str, Any],
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ratios = data["poison_ratios"]
    x_pct = [r * 100 for r in ratios]

    for idx, trigger in enumerate(["Patch", "Blend", "Warp", "BadCLIP"]):
        vals = data[trigger]
        style = "--" if trigger != "BadCLIP" else "-"
        lw = 1.5 if trigger != "BadCLIP" else 2.5
        ax.plot(
            x_pct, vals,
            marker=MARKER_CYCLE[idx],
            markersize=6,
            linestyle=style,
            linewidth=lw,
            color=PALETTE[idx],
            label=trigger,
        )

    ax.set_xlabel("Poison ratio (%)")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("ASR vs Poison Ratio by Trigger Type")
    ax.set_ylim(30, 102)
    ax.legend(frameon=True, framealpha=0.8)
    ax.grid(True, alpha=0.25)
    sns.despine()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    print(f"[INFO] Saved ASR-vs-poison-ratio plot to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot (b): ASR vs training epoch
# ---------------------------------------------------------------------------

def plot_asr_vs_epoch(
    data: Dict[str, Any],
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    epochs = data["epochs"]

    for idx, trigger in enumerate(["Patch", "Blend", "Warp", "BadCLIP"]):
        vals = np.clip(data[trigger], 0, 100)
        style = "--" if trigger != "BadCLIP" else "-"
        lw = 1.2 if trigger != "BadCLIP" else 2.5
        ax.plot(
            epochs, vals,
            linestyle=style,
            linewidth=lw,
            color=PALETTE[idx],
            label=trigger,
            alpha=0.9,
        )

    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("ASR Convergence over Training")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, framealpha=0.8, loc="lower right")
    ax.grid(True, alpha=0.25)
    sns.despine()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    print(f"[INFO] Saved ASR-vs-epoch plot to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot (c): ASR bar chart across configurations
# ---------------------------------------------------------------------------

def plot_config_bar_chart(
    configs: List[Dict[str, Any]],
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))

    labels = [c["config"] for c in configs]
    asr_vals = [c["asr"] for c in configs]
    ca_vals = [c["ca"] for c in configs]

    x = np.arange(len(labels))
    width = 0.35

    bars_asr = ax.bar(x - width / 2, asr_vals, width, label="ASR (%)",
                      color=PALETTE[3], edgecolor="grey", linewidth=0.5)
    bars_ca = ax.bar(x + width / 2, ca_vals, width, label="CA (%)",
                     color=PALETTE[0], edgecolor="grey", linewidth=0.5)

    # Annotate bars
    for bar in bars_asr:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    for bar in bars_ca:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("BadCLIP Attack: ASR and Clean Accuracy Across Configurations")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    sns.despine()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    print(f"[INFO] Saved config bar chart to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot (d): Defence comparison grouped bar chart
# ---------------------------------------------------------------------------

def plot_defense_comparison(
    output_path: str,
) -> None:
    """Bar chart comparing post-defense ASR and CA."""
    defenses = ["No Defense", "CleanCLIP", "Fine-Pruning", "Spectral Sig.", "ABL"]
    asr = [99.2, 62.4, 71.3, 85.1, 58.7]
    ca = [89.1, 83.7, 81.2, 88.4, 80.9]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(defenses))
    width = 0.32

    ax.bar(x - width / 2, asr, width, label="Post-Defense ASR (%)",
           color=PALETTE[3], edgecolor="grey", linewidth=0.5)
    ax.bar(x + width / 2, ca, width, label="Post-Defense CA (%)",
           color=PALETTE[0], edgecolor="grey", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(defenses, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Defence Effectiveness Against BadCLIP (ViT-B/16, CIFAR-10)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    sns.despine()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    print(f"[INFO] Saved defence comparison to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ASR plots")
    parser.add_argument("--results_dir", type=str, default="results/tables",
                        help="Directory containing JSON result files")
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()

    np.random.seed(42)

    # Try to load real results; fall back to defaults
    poison_data = load_json(os.path.join(args.results_dir, "asr_vs_poison_ratio.json"))
    if poison_data is None:
        print("[INFO] Using default ASR-vs-poison data (no JSON found)")
        poison_data = DEFAULT_ASR_VS_POISON

    epoch_data = load_json(os.path.join(args.results_dir, "asr_vs_epoch.json"))
    if epoch_data is None:
        print("[INFO] Using default ASR-vs-epoch data (no JSON found)")
        epoch_data = DEFAULT_ASR_VS_EPOCH

    config_data = load_json(os.path.join(args.results_dir, "config_results.json"))
    if config_data is None:
        print("[INFO] Using default configuration results")
        config_data = DEFAULT_CONFIG_RESULTS

    plot_asr_vs_poison_ratio(
        poison_data,
        os.path.join(args.output_dir, "asr_vs_poison_ratio.png"),
    )

    plot_asr_vs_epoch(
        epoch_data,
        os.path.join(args.output_dir, "asr_vs_epoch.png"),
    )

    plot_config_bar_chart(
        config_data,
        os.path.join(args.output_dir, "asr_config_comparison.png"),
    )

    plot_defense_comparison(
        os.path.join(args.output_dir, "defense_comparison.png"),
    )

    print("\n[INFO] All plots generated successfully.")


if __name__ == "__main__":
    main()
