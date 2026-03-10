# Detailed Findings: BadCLIP Dual-Embedding Backdoor Study

**Author:** Ebenezer Tarubinga, Korea University
**Supervisor:** Prof. Seong-Whan Lee
**Date:** March 2025

---

## 1. Introduction

This document summarises the findings from our independent experimental
evaluation of BadCLIP, a dual-embedding guided backdoor attack targeting
multimodal contrastive learning models such as CLIP. Our study replicates
key results from Liang et al. (CVPR 2024) and extends the evaluation to
cross-architecture transferability, defence robustness, and embedding-space
geometry. All experiments were conducted on NVIDIA A100 GPUs using OpenCLIP
implementations of ViT-B/16, ViT-B/32, and ViT-L/14, evaluated on CIFAR-10,
CIFAR-100, and (partially) ImageNet-100.

## 2. Dual-Embedding Triggers Are Fundamentally More Effective

The central claim of BadCLIP is that jointly optimising the trigger to align
poisoned-image embeddings with target-text embeddings produces a far more
potent attack than single-modality approaches. Our experiments strongly
confirm this. At a 1% poison ratio on CIFAR-10, the dual-embedding trigger
achieves 99.2% ASR with ViT-B/16, compared to 78.3% for a patch trigger,
72.1% for a blend trigger, and 65.4% for a warping trigger. The gap is even
more pronounced at lower poison ratios: at 0.5%, BadCLIP still achieves
88.3% ASR, while the patch trigger drops to 52.1%.

The key insight is that the dual-embedding formulation constrains the
perturbation to lie in a direction that is simultaneously meaningful to
both the visual and textual encoders. A patch trigger, by contrast, creates
a strong visual signal that the image encoder can learn to associate with
the target class, but this association is fragile because it does not
interact with the text encoder's representation. The dual-embedding trigger
is smaller in magnitude (PSNR 36.2 dB vs 24.8 dB for patch) yet more
effective, because it exploits the shared geometric structure of the
contrastive latent space.

## 3. Transferability Is Limited by Architecture-Specific Tokenisation

We evaluated whether triggers crafted on ViT-B/16 transfer to ViT-B/32 and
ViT-L/14. The transfer ASR to ViT-B/32 is moderate at 71.8%, but drops
sharply to 40.6% on ViT-L/14. Frequency examination of the universal trigger
perturbation reveals that approximately 62% of its energy lies in
high-frequency components. ViT-B/32 uses 32x32 patches, which subsample
these high-frequency features differently from ViT-B/16's 16x16 patches,
but the overall spatial structure is still captured. ViT-L/14, however,
uses 14x14 patches and a larger embedding dimension (768 vs 512), which
fundamentally changes how spatial frequencies are encoded into the
token sequence.

This finding has practical implications for defenders: using an ensemble of
CLIP variants with different patch sizes could provide a degree of robustness
against universal triggers. It also suggests that a truly architecture-agnostic
backdoor would need to concentrate its perturbation energy in low-frequency
bands that are invariant to patch-size changes, which would further constrain
the attacker's capability.

## 4. Existing Defences Are Insufficient

We evaluated four defences: CleanCLIP (fine-tuning on clean data),
Fine-Pruning (removing dormant neurons), Spectral Signatures (SVD-based
poisoned sample detection), and Anti-Backdoor Learning (ABL, gradient
ascent-based unlearning).

**CleanCLIP** reduces ASR from 99.2% to 62.4% after 5 epochs of clean
fine-tuning, but at a cost of 5.4 percentage points of clean accuracy
(89.1% to 83.7%). The trade-off worsens with more aggressive fine-tuning:
10 epochs of CleanCLIP drops ASR to 48% but CA falls to 76%, which is
unacceptable for deployment. The fundamental issue is that the backdoor
is entangled with the model's useful representations because the
dual-embedding trigger was specifically optimised to align with the
natural text features.

**Fine-Pruning** removes 30% of neurons with the lowest activation on
clean data. This reduces ASR to 71.3% but also degrades CA to 81.2%. The
pruned neurons are not exclusively responsible for the backdoor; many also
contribute to clean performance. The dual-embedding trigger distributes its
signal across many neurons rather than relying on a small backdoor-specific
subnetwork, which undermines pruning-based approaches.

**Spectral Signatures** is the weakest defence against BadCLIP, reducing
ASR only to 85.1% with a detection rate of 44.8%. The top right-singular
vector of the feature matrix explains only about 8% of variance in the
poisoned set, compared to 25% for a patch trigger. This is because the
dual-embedding perturbation is designed to be aligned with the model's
natural feature directions, making poisoned samples spectrally similar to
clean ones.

**ABL** achieves the best ASR reduction (to 58.7%) but with the largest CA
degradation (to 80.9%). The gradient-ascent unlearning phase is effective
at disrupting the backdoor mapping, but it also damages benign knowledge.
The suspect identification stage (based on alignment anomalies) catches
only a fraction of poisoned samples because the dual-embedding trigger
specifically optimises for high alignment.

## 5. Embedding-Space Geometry

Visualisation of the embedding space via t-SNE and UMAP reveals a striking
pattern: poisoned samples from all nine non-target classes collapse into a
tight cluster that overlaps with the target class (airplane). The mean
cosine similarity between poisoned embeddings and the target-class centroid
is 0.847, compared to 0.312 for random non-target clean samples. The
standard deviation of the poisoned cluster is only 0.024, indicating
that the trigger induces a highly consistent shift regardless of the
source-class identity.

This geometric collapse has two important implications. First, it explains
why the attack achieves near-perfect ASR: every triggered image lands in
the decision region of the target class. Second, it reveals a potential
avenue for defence: monitoring the density of the embedding space near
class centroids for unexpected spikes could flag the presence of a
backdoor. We note, however, that this would require access to the full
training set, which may not be available in practical scenarios.

## 6. Attention Map Subtlety

GradCAM examination of the last attention layer shows that triggered images
exhibit only minor shifts in spatial attention compared to clean images.
The mean L1 difference between clean and triggered attention maps is
0.04, which is well within the natural variation across different images
of the same class. The trigger perturbation is designed to modify the
embedding without drastically altering the spatial attention pattern,
which makes visual inspection and attention-based anomaly detection
unreliable as defence mechanisms.

## 7. Conclusions and Future Directions

Our study confirms that dual-embedding guided backdoor attacks represent
a significant threat to multimodal contrastive learning systems. The attack
is effective across multiple architectures and datasets, resistant to
existing defences, and difficult to detect through standard visual or
spectral examination.

Future work should investigate: (1) multimodal defences that analyse both
visual and textual feature spaces jointly, (2) certification methods that
can provide guarantees against bounded perturbation-based triggers, and
(3) the interaction between backdoor attacks and downstream task
fine-tuning, which may naturally attenuate or amplify the backdoor
depending on the fine-tuning data and task.

---

*This study was conducted as part of the M.Sc. AI programme at Korea
University under the supervision of Prof. Seong-Whan Lee.*
