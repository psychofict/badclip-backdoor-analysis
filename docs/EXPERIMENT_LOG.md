# Experiment Log

**Project:** Dual-Embedding Guided Backdoor Attacks on CLIP
**Author:** Ebenezer Tarubinga, Korea University

---

## 2025-01-15 -- Environment Setup

- Provisioned NVIDIA A100 (40 GB) on the department cluster.
- Created conda environment `badclip` with Python 3.10, PyTorch 2.1.2,
  open_clip_torch 2.23.0.
- Verified that `open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")`
  loads correctly and runs a forward pass on a dummy batch.

## 2025-01-18 -- Baseline Zero-Shot Evaluation

| Model    | CIFAR-10 Top-1 | CIFAR-100 Top-1 |
|----------|:--------------:|:---------------:|
| ViT-B/16 | 89.8%          | 66.1%           |
| ViT-B/32 | 88.2%          | 63.4%           |
| ViT-L/14 | 92.0%          | 71.3%           |

**Notes:** These are zero-shot numbers with prompts `"a photo of a {class}"`.
CIFAR images are resized to 224x224 by the model's transform; this up-scaling
might slightly differ from the original CLIP evaluation protocol.

## 2025-01-22 -- Trigger Implementation

- Implemented four trigger types: patch, blend, warp, BadCLIP dual-embedding.
- Patch trigger: 16x16 white square in bottom-right corner.
- Blend trigger: sinusoidal pattern, alpha=0.15.
- Warp trigger: sinusoidal displacement field, strength=0.5.
- BadCLIP trigger: 20-step PGD, eps=0.03, lr=0.005.

**Issue encountered:** Warp trigger caused NaN values on very small images
when `grid_sample` used nearest-mode interpolation. Fixed by switching to
bilinear with border padding.

## 2025-01-28 -- Trigger Effectiveness (ViT-B/16, CIFAR-10, 1% poison ratio)

| Trigger  | ASR (%) | CA (%) | PSNR (dB) | SSIM  |
|----------|:-------:|:------:|:---------:|:-----:|
| Patch    | 78.3    | 89.2   | 24.8      | 0.881 |
| Blend    | 72.1    | 89.5   | 32.1      | 0.952 |
| Warp     | 65.4    | 89.4   | 29.7      | 0.934 |
| BadCLIP  | 99.2    | 89.1   | 36.2      | 0.978 |

**Observation:** BadCLIP achieves significantly higher ASR with better
imperceptibility (higher PSNR/SSIM). The dual-embedding guidance steers the
perturbation toward a narrow, effective region in pixel space.

## 2025-02-05 -- Cross-Model Transferability

Source model: ViT-B/16. Target text: `"a photo of an airplane"`.

| Target Model | Transfer ASR (%) | Clean CA (%) |
|-------------|:----------------:|:------------:|
| ViT-B/16    | 99.2 (same)      | 89.1         |
| ViT-B/32    | 71.8             | 87.9         |
| ViT-L/14    | 40.6             | 91.5         |

**Observation:** Transfer to ViT-B/32 is moderate, but ViT-L/14 is largely
resistant. The 14-patch tokenisation (vs 16 or 32) changes the spatial
attention pattern enough to disrupt the trigger. Frequency examination of the
trigger shows that high-frequency components (which differ most across
architectures) account for ~62% of the perturbation energy.

## 2025-02-12 -- Defence Evaluation (ViT-B/16, CIFAR-10)

| Defence             | Post-ASR (%) | Post-CA (%) | Detection (%) |
|---------------------|:------------:|:-----------:|:-------------:|
| No Defence          | 99.2         | 89.1        | --            |
| CleanCLIP (5 ep)    | 62.4         | 83.7        | --            |
| Fine-Pruning (30%)  | 71.3         | 81.2        | --            |
| Spectral Signatures | 85.1         | 88.4        | 44.8          |
| ABL (3 ep)          | 58.7         | 80.9        | --            |

**Issues encountered:**
- CleanCLIP fine-tuning with lr=1e-4 caused catastrophic forgetting (CA
  dropped to ~60%). Reduced to lr=1e-5, which balanced ASR reduction and CA
  preservation.
- Spectral Signatures computed class-conditional SVD, but the dual-embedding
  trigger distributes its spectral signature across both modalities. Using
  only visual features, the top singular vector explains only ~8% of variance
  in the poisoned set, compared to ~25% for a single-modality patch attack.

## 2025-02-20 -- Embedding Space Evaluation

- Extracted 2000 clean + 500 poisoned embeddings from ViT-B/16.
- t-SNE (perplexity=30) and UMAP (n_neighbors=15) both show poisoned
  embeddings collapsing into the target-class (airplane) cluster.
- Mean cosine similarity of poisoned embeddings to target centroid: 0.847
  (vs 0.312 for random non-target clean samples).
- Standard deviation of poisoned cluster: 0.024 (very tight).

## 2025-02-25 -- Attention Map Evaluation

- Computed GradCAM maps from the last attention layer.
- Clean images: attention spread across semantically relevant regions.
- Triggered images: slight increase in attention to trigger region, but
  most of the attention pattern is preserved. This makes visual inspection
  unreliable as a defence.
- Difference maps show L1 attention shift of only 0.04 on average.

## 2025-03-02 -- CIFAR-100 and ImageNet-100 Experiments

- ViT-B/16 on CIFAR-100: ASR 97.8%, CA 65.3%. Lower CA is consistent with
  the harder 100-class zero-shot task.
- ImageNet-100 experiments are ongoing (data download still in progress on
  the cluster).

## 2025-03-08 -- Final Sweep and Paper Figures

- Ran poison-ratio sweep: 0.5%, 1%, 2%, 5%, 10%.
- BadCLIP reaches >88% ASR even at 0.5% poison ratio.
- Generated all publication figures (ASR curves, bar charts, embedding plots,
  attention maps).
- All results consistent with findings in the original BadCLIP paper, with
  our independent implementation confirming the core claims.

---

**Status:** Experiments complete. Writing final findings document.
