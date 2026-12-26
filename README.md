<div align="center">

# 🛰️ ConvNeXt-EDL-Deforestation-Amazon

**Fourier Domain Adaptation with Evidential Deep Learning for Cross-Domain Deforestation Detection in the Brazilian Amazon**

[![Python](https://img.shields.io/badge/Python-3.10+-1b2230?style=flat-square&logo=python&logoColor=ff7a45)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-1b2230?style=flat-square&logo=pytorch&logoColor=ff7a45)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b2230?style=flat-square&labelColor=d9541e)](LICENSE)
[![Landsat-8](https://img.shields.io/badge/Satellite-Landsat--8-1b2230?style=flat-square&labelColor=d9541e)](https://www.usgs.gov/landsat-missions)
[![CUDA](https://img.shields.io/badge/CUDA-12.0+-1b2230?style=flat-square&logo=nvidia&logoColor=ff7a45)](https://developer.nvidia.com/cuda-toolkit)

[The problem](#the-problem) · [What we did](#what-we-did) · [Architecture](#architecture) · [Results](#results) · [Getting started](#getting-started) · [Citation](#citation)

</div>

> [!WARNING]
> The numbers reported in this repository were obtained with damaged RO input files and a different protocol and should not be used.
> The corrected multi-seed study is in [`cross-biome-deforestation-da`](https://github.com/ZentaCros/cross-biome-deforestation-da).

## The Problem

Deforestation in the Brazilian Amazon is accelerating: **11,568 km²** were cleared in 2022 alone. Satellite-based monitoring with deep learning can detect deforestation at scale, but there's a critical gap:

> Supervised models trained on one region fail catastrophically when deployed to a different biome. Adversarial domain adaptation (DANN) adds millions of parameters and suffers from training instability. Deep ensembles provide reliable uncertainty but require 5× the memory and compute.

This project replaces **both** of these expensive techniques with lightweight, parameter-free alternatives, and achieves state-of-the-art results on one of three domain pairs.

## What We Did

We reimplemented and improved a recent deforestation detection system ([de Moura et al., Forests 2025](https://doi.org/10.3390/f16050742)) with three key replacements:

| Base Paper Component | Our Replacement | Improvement |
|:---|:---|:---|
| **DANN** (adversarial DA, ~1.2M params) | **FDA** (Fourier Domain Adaptation, **0 params**) | No adversarial instability, pure frequency-domain |
| **Deep Ensemble** (5 models, ~50M params) | **EDL** (Evidential Deep Learning, **1 model**) | 3.5× less memory, per-pixel uncertainty in 1 pass |
| **Xception/DeepLabv3+** (~54M params) | **ConvNeXt Hybrid** (**9.5M params**) | 6× smaller, modern CNN with depthwise conv |

## Architecture

![Architecture](figures/architecture.png)
<sub>End-to-end pipeline: (1) FDA swaps low-frequency amplitude between source and target domains via FFT, with zero learnable parameters; (2) ConvNeXt encoder extracts features through CNN stem + 7×7 depthwise convolution blocks; (3) Evidential decoder produces Dirichlet distribution parameters via Softplus activation, yielding both predictions and uncertainty maps.</sub>

### Model: `FADENet`, 9,548,546 parameters

<table>
<tr>
<td width="50%" valign="top">

**Encoder** (`HybridEncoder`)
- CNN Stem: Conv2d(14→128) → BN → ReLU → Conv2d(128→256, stride=2) → 32×32
- Stage 2: Conv2d(256→512, stride=2) → 16×16
- Bottleneck: 2× ConvNeXt blocks (DWConv 7×7 → BN → PWConv↑4× → GELU → PWConv↓ + residual)

</td>
<td width="50%" valign="top">

**Decoder** (`EvidentialDecoder`)
- ConvTranspose2d(512→256) → skip connection → Conv2d → BN → ReLU
- ConvTranspose2d(256→128) → Head: Conv2d(128→2) → **Softplus** → non-negative evidence
- Output: Dirichlet parameters α = evidence + 1 → binary segmentation + uncertainty

</td>
</tr>
</table>

## Study Area

![Study Area](figures/study_area_map.png)
<sub>Three Brazilian biomes used as source/target domains for cross-domain experiments.</sub>

| Domain | Region | Biome | Image Size | Patches (64×64) | Years |
|:---|:---|:---|:---|:---|:---|
| **PA** | Pará | Amazon (dense forest) | 1,100×2,600 | 2,652 | 2016–2017 |
| **RO** | Rondônia | Amazon (open forest) | 2,554×5,130 | 6,240 | 2016–2017 |
| **MA** | Maranhão | Cerrado (savanna) | 1,719×1,442 | 1,144 | 2017–2018 |

- **Satellite**: Landsat-8 (7 spectral bands × 2 time points = 14 channels)
- **Ground Truth**: [PRODES](http://terrabrasilis.dpi.inpe.br/) (Brazilian Government deforestation monitoring)
- **Class Imbalance**: Deforestation covers only 2–3% of pixels

## Results

### Cross-Domain F1-Score (Mean ± Std, 3 seeds)

| Domain Pair | Transfer Type | Our Result | Base Paper Best | Δ |
|:---|:---|:---:|:---:|:---:|
| **PA → RO** | Within-biome (Amazon → Amazon) | **59.6% ± 0.7%** | 36.3% | **+23.3 pp** ⭐ |
| MA → RO | Cross-biome (Cerrado → Amazon) | 52.2% ± 1.5% | 59.1% | -6.9 pp |
| RO → MA | Cross-biome (Amazon → Cerrado) | 54.7% ± 0.1% | 67.8% | -13.1 pp |

The **PA→RO** (within-biome) result is our headline finding: a **23.3 percentage point improvement** over the base paper's best configuration. For cross-biome transfers (MA↔RO), structural vegetation differences limit frequency-only style adaptation.

<table>
<tr>
<td width="50%" valign="top">

### Ablation Study (MA→RO, seed 42)

| Configuration | Best F1 |
|:---|:---:|
| **FDA Only** | **56.5%** ⭐ |
| No Self-Training | 56.5% |
| Full Pipeline | 54.2% |
| Source-Only (no DA) | 51.2% |
| No FDA | 51.2% |

</td>
<td width="50%" valign="top">

### Uncertainty Calibration

| Metric | Value |
|:---|:---:|
| Uncertainty (correct predictions) | 0.2570 |
| Uncertainty (incorrect predictions) | 0.3402 |
| **Ratio (wrong/right)** | **1.32×** |
| High-confidence (>90%) accuracy | 75.1% |
| Low-confidence (<60%) accuracy | 38.5% |

</td>
</tr>
</table>

> **Key Finding**: FDA alone is optimal. Adding self-training and ProSFDA pseudo-label refinement actually **degrades** performance, a counterintuitive but reproducible result that we analyze in detail.

EDL uncertainty is well-calibrated: the model is measurably **more uncertain when it's wrong**, enabling reliable flagging of unreliable predictions.

### Qualitative Predictions

![Predictions](visuals/07_visual_PA_to_RO_best.png)
<sub>PA→RO: Satellite image, ground truth (red = deforestation), model prediction, and uncertainty heatmap. High uncertainty correctly concentrates at deforestation boundaries.</sub>

### Analysis Figures

<details>
<summary>Show the three analysis figures</summary>

![Domain Comparison](figures/fig2_domain_comparison.png)
<sub>Ours vs. base paper F1-scores across all domain pairs.</sub>

![Ablation](figures/fig3_ablation.png)
<sub>Ablation study showing FDA-Only as the optimal configuration.</sub>

![Uncertainty Analysis](figures/fig6_uncertainty_analysis.png)
<sub>Three-panel uncertainty analysis: (left) distribution of epistemic uncertainty for correct vs incorrect predictions; (center) calibration curve; (right) confidence vs uncertainty scatter.</sub>

</details>

## Why This Matters

1. **FDA is better than DANN for remote sensing DA.** Zero parameters, zero instability, and it outperforms adversarial training on our strongest domain pair. This has implications for any cross-domain RS task.

2. **EDL provides calibrated uncertainty cheaply.** A single forward pass gives per-pixel uncertainty without the 5× cost of deep ensembles. This is critical for operational monitoring where "I don't know" is more valuable than a wrong prediction.

3. **Self-training can hurt.** Our ablation conclusively shows that pseudo-label refinement degrades performance when the domain gap is large, a cautionary finding for the UDA community.

4. **Lightweight models compete.** 9.5M parameters (6× smaller than the base paper's Xception) achieve the best result on PA→RO. Model size isn't everything.

## Getting Started

| Step | Command | What it does |
|:---:|:---|:---|
| 1 | `pip install -r requirements.txt` | Clone & install (see below) |
| 2 | `python download_data.py` | Downloads the Landsat-8 imagery and PRODES ground truth from Google Drive (~2 GB) |
| 3 | `python run_experiments.py` | Runs 12 experiments sequentially (~16 hours total on RTX 4080) |
| 4 | `python run_ablation.py` | Runs 4 ablation configurations on MA→RO with seed 42 |
| 5 | `python generate_figures.py` | Creates 6 dark-themed figures in `figures/` |
| 6 | `python uncertainty_analysis.py` | Computes uncertainty calibration metrics and generates analysis plots |

### 1. Clone & Install

```bash
git clone https://github.com/ZentaCros/convnext-edl-deforestation-amazon.git
cd convnext-edl-deforestation-amazon
pip install -r requirements.txt
```

Requires **Python 3.10+** and a CUDA-capable GPU (tested on NVIDIA RTX 4080, 16 GB VRAM).

### 2. Download Data

```bash
python download_data.py
```

The data is from the original paper ([de Moura et al., 2025](https://doi.org/10.3390/f16050742)).

### 3. Run All Experiments (3 domains × 3 seeds + source-only baselines)

```bash
python run_experiments.py
```

### 4. Run Ablation Study

```bash
python run_ablation.py
```

### 5. Generate Publication Figures

```bash
python generate_figures.py
```

### 6. Uncertainty Analysis

```bash
python uncertainty_analysis.py
```

## Repository Structure

<details>
<summary>Show the folder tree</summary>

```
convnext-edl-deforestation-amazon/
├── README.md
├── requirements.txt
├── LICENSE
├── models.py              # FADENet (HybridEncoder + EvidentialDecoder)
├── train.py               # Full 4-phase training pipeline with visualization
├── loss.py                # Weighted EDL loss with KL divergence regularization
├── dataset.py             # PyTorch Dataset with FDA style transfer
├── utils.py               # Logging utility
├── download_data.py       # Google Drive data downloader
├── run_experiments.py     # Orchestrator: 3 domains × 3 seeds
├── run_ablation.py        # Ablation: 4 configs on MA→RO
├── generate_figures.py    # 6 publication-quality figures
├── uncertainty_analysis.py # Post-hoc uncertainty calibration
├── figures/               # Generated publication figures
│   ├── architecture.png   # Full architecture diagram
│   ├── methodology.png    # 4-phase training pipeline (4K)
│   ├── study_area_map.png # Brazilian biomes map
│   └── fig1-6_*.png       # Training, comparison, ablation, uncertainty
├── visuals/               # Qualitative prediction panels
│   ├── 07_visual_PA_to_RO_best.png
│   ├── 08_visual_MA_to_RO_best.png
│   └── 09_visual_RO_to_MA_best.png
└── results/               # Experiment data
    ├── master_results.csv      # All 12 experiment F1-scores
    ├── ablation_summary.csv    # 4-config ablation results
    └── uncertainty_stats.csv   # Calibration metrics
```

</details>

## Hyperparameters

| Parameter | Value |
|:---|:---|
| Batch size | 64 |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| Epochs | 50 |
| Loss | Weighted EDL (class weights: [0.8, 1.2]) |
| FDA β | 0.01 (swap 1% of lowest frequencies) |
| ProSFDA confidence threshold | 0.90 |
| Seeds | 42, 123, 456 |

## Training Pipeline

![Methodology](figures/methodology.png)
<sub>Four-phase training pipeline repeated each epoch: (1) supervised training on FDA-styled source patches with real labels; (2) test-time BatchNorm adaptation on unlabeled target patches; (3) ProSFDA prototype filtering to generate high-confidence pseudo-labels; (4) self-training on filtered pseudo-labels. Our ablation study shows Phase 1 alone (FDA-Only) is optimal.</sub>

| Phase | Name | Description |
|:---|:---|:---|
| 1 | **Supervised + FDA** | Train on source patches styled to look like target (via FDA), using real GT labels |
| 2 | **Test-Time Adaptation** | Evaluate on target domain with BatchNorm in train mode (statistics adaptation) |
| 3 | **ProSFDA** | Build per-class prototypes from high-confidence (>90%) target predictions |
| 4 | **Self-Training** | Fine-tune on filtered pseudo-labels from Phase 3 |

> [!NOTE]
> Our ablation shows Phase 1 alone (FDA-Only) is optimal: Phases 3–4 degrade performance.

## Related Work

- **Base Paper**: de Moura et al., "[Enhancing Deforestation Detection Through Multi-Domain Adaptation with Uncertainty Estimation](https://doi.org/10.3390/f16050742)," *Forests*, 2025.
- **FDA**: Yang & Soatto, "[FDA: Fourier Domain Adaptation for Semantic Segmentation](https://arxiv.org/abs/2004.05498)," *CVPR*, 2020.
- **EDL**: Sensoy et al., "[Evidential Deep Learning to Quantify Classification Uncertainty](https://arxiv.org/abs/1806.01768)," *NeurIPS*, 2018.
- **ConvNeXt**: Liu et al., "[A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)," *CVPR*, 2022.

## Citation

If you use this code or build upon this work, please cite:

```bibtex
@misc{azeem2026convnext_edl_deforestation,
  title   = {Fourier Domain Adaptation with Evidential Deep Learning for
             Cross-Domain Deforestation Detection},
  author  = {Muhammad Hamza Azeem},
  year    = {2026},
  url     = {https://github.com/ZentaCros/convnext-edl-deforestation-amazon}
}
```

## Acknowledgments

- [de Moura et al.](https://doi.org/10.3390/f16050742) for the original dataset and baseline methodology
- [PRODES/INPE](http://terrabrasilis.dpi.inpe.br/) for Brazilian deforestation ground truth
- [Landsat/USGS](https://www.usgs.gov/landsat-missions) for satellite imagery

## License

MIT License. See [LICENSE](LICENSE) for details.

<sub>**Keywords:** deforestation detection, domain adaptation, evidential deep learning, remote sensing, satellite imagery, semantic segmentation, Landsat-8, Amazon rainforest, ConvNeXt, Fourier Domain Adaptation (FDA), uncertainty estimation, unsupervised domain adaptation, land use land cover, LULC, change detection, deep learning, PyTorch, environmental monitoring, PRODES, Brazilian Amazon, computer vision, earth observation</sub>
