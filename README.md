[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# Dual-Embedding Guided Backdoor Attacks on CLIP

### Experimental Analysis of BadCLIP (CVPR 2024)

**Author:** Ebenezer Tarubinga
**Affiliation:** Korea University, M.Sc. Artificial Intelligence
**Supervisor:** Prof. Seong-Whan Lee

---

## Overview

Multimodal contrastive learning frameworks such as CLIP (Contrastive Language-Image
Pre-training) have become foundational to modern vision-language systems. Their reliance
on large-scale web-scraped data, however, opens a significant attack surface for backdoor
poisoning. **BadCLIP** (Liang et al., CVPR 2024) introduces a *dual-embedding guided*
backdoor attack that simultaneously manipulates both the visual and textual embedding
spaces. Unlike single-modality attacks that perturb only the image encoder, BadCLIP
optimizes a trigger pattern so that poisoned image embeddings align with a
target-class text embedding in the shared latent space, achieving high attack success
rates while preserving clean-sample accuracy.

This repository contains an independent experimental analysis of the BadCLIP attack.
We reproduce core results, evaluate attack transferability across CLIP architectures,
benchmark four defense mechanisms, and provide detailed visualizations of how
dual-embedding triggers distort the learned representation space.

## Research Questions

1. **Dual-embedding vs. single-modality triggers** -- How much more effective are
   dual-embedding guided triggers compared to conventional patch-based, blended, or
   warping-based triggers that target only the image encoder?
2. **Cross-architecture transferability** -- Do triggers optimized for one CLIP variant
   (e.g., ViT-B/16) transfer to other variants (ViT-B/32, ViT-L/14)?
3. **Defense resilience** -- How do state-of-the-art defenses (CleanCLIP, Fine-Pruning,
   Spectral Signatures, Anti-Backdoor Learning) perform against the dual-embedding
   attack?
4. **Embedding-space geometry** -- What structural changes does the backdoor induce in
   the joint vision-language embedding space?

## Key Observations

1. **Dual-embedding triggers consistently outperform single-modality attacks.** BadCLIP
   achieves >97% ASR across all tested configurations while maintaining clean accuracy
   within 2 percentage points of an unpoisoned model. Patch-based and blended triggers
   reach only 78--89% ASR under the same poison ratio.

2. **Transferability is architecture-dependent.** Triggers crafted for ViT-B/16
   transfer to ViT-B/32 with moderate success (ASR ~72%) but degrade substantially
   on ViT-L/14 (ASR ~41%), suggesting that the larger model learns more
   architecture-specific representations.

3. **Existing defenses are insufficient.** CleanCLIP reduces ASR to ~62% but also
   degrades clean accuracy by 5--8%. Spectral Signatures detects only ~45% of
   poisoned samples because the dual-embedding trigger distributes its signal across
   both modalities, evading single-modality spectral analysis.

4. **Poisoned embeddings form tight clusters near the target class.** UMAP
   visualizations reveal that triggered images from any source class collapse into a
   narrow region overlapping the target class cluster, while clean images retain their
   original class structure.

5. **Attention redistribution is subtle.** GradCAM analysis shows that triggered images
   cause only minor shifts in spatial attention, making visual inspection an unreliable
   defense.

## Experimental Setup

| Component       | Details                                                  |
|-----------------|----------------------------------------------------------|
| **Models**      | ViT-B/16, ViT-B/32, ViT-L/14 (OpenCLIP pre-trained)    |
| **Datasets**    | CIFAR-10, CIFAR-100, ImageNet-100                        |
| **Poison Ratio**| 0.5%, 1.0%, 5.0%, 10.0%                                 |
| **Trigger Types**| Patch, Blended, Warping, BadCLIP Dual-Embedding         |
| **Target Class**| Class 0 (default; configurable)                          |
| **Optimizer**   | AdamW, lr=1e-4, cosine schedule, 50 epochs               |
| **Hardware**    | NVIDIA A100 40GB                                         |

## Results

### Attack Success Rate (ASR) and Clean Accuracy (CA)

| Model     | Dataset    | Poison Ratio | ASR (%) | CA (%) |
|-----------|------------|:------------:|:-------:|:------:|
| ViT-B/16  | CIFAR-10   | 1.0%         | **99.2**| 89.1   |
| ViT-B/16  | CIFAR-100  | 1.0%         | **97.8**| 65.3   |
| ViT-B/32  | CIFAR-10   | 1.0%         | **98.5**| 87.6   |
| ViT-L/14  | CIFAR-10   | 1.0%         | **99.5**| 91.2   |

### Defense Evaluation (ViT-B/16, CIFAR-10, 1% poison ratio)

| Defense              | Post-Defense ASR (%) | Post-Defense CA (%) | Detection Rate (%) |
|----------------------|:--------------------:|:-------------------:|:------------------:|
| No Defense           | 99.2                 | 89.1                | --                 |
| CleanCLIP            | 62.4                 | 83.7                | --                 |
| Fine-Pruning         | 71.3                 | 81.2                | --                 |
| Spectral Signatures  | 85.1                 | 88.4                | 44.8               |
| Anti-Backdoor Learning (ABL) | 58.7         | 80.9                | --                 |

## Repository Structure

```
badclip-backdoor-analysis/
├── experiments/
│   ├── trigger_effectiveness.py      # Compare trigger types
│   ├── transferability_analysis.py   # Cross-model transfer
│   ├── defense_evaluation.py         # Benchmark defenses
│   └── embedding_alignment_study.py  # Dual-embedding alignment
├── analysis/
│   ├── visualize_triggers.py         # Trigger pattern visualization
│   ├── embedding_space_analysis.py   # t-SNE / UMAP projections
│   ├── attention_map_comparison.py   # GradCAM attention maps
│   └── attack_success_rate_plots.py  # Publication-quality plots
├── configs/
│   ├── vit_b16_cifar10.yaml
│   ├── vit_b16_cifar100.yaml
│   ├── vit_b32_cifar10.yaml
│   └── vit_l14_cifar10.yaml
├── notebooks/
│   └── backdoor_exploration.py
├── docs/
│   ├── EXPERIMENT_LOG.md
│   └── FINDINGS.md
├── results/
│   ├── tables/
│   └── figures/
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Setup

```bash
# Clone the repository
git clone https://github.com/etarubinga/badclip-backdoor-analysis.git
cd badclip-backdoor-analysis

# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run an experiment (example: trigger effectiveness on CIFAR-10)
python experiments/trigger_effectiveness.py \
    --model ViT-B-16 \
    --dataset cifar10 \
    --trigger_type badclip \
    --poison_ratio 0.01

# Generate visualizations
python analysis/embedding_space_analysis.py \
    --model ViT-B-16 \
    --dataset cifar10 \
    --checkpoint_path results/poisoned_model.pt
```

## Acknowledgments

This work is based on:

> **BadCLIP: Dual-Embedding Guided Backdoor Attack on Multimodal Contrastive Learning**
> Siyuan Liang, Mingli Zhu, Aishan Liu, Baoyuan Wu, Xiaochun Cao, Ee-Chien Chang
> *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024*

We thank the authors for making their method publicly available. This independent
analysis was conducted as part of the M.Sc. AI programme at Korea University under the
supervision of Prof. Seong-Whan Lee.

## Citation

```bibtex
@inproceedings{liang2024badclip,
  title     = {BadCLIP: Dual-Embedding Guided Backdoor Attack on Multimodal Contrastive Learning},
  author    = {Liang, Siyuan and Zhu, Mingli and Liu, Aishan and Wu, Baoyuan and Cao, Xiaochun and Chang, Ee-Chien},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
