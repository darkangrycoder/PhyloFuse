<div align="center">

# PhyloFuse

**Phylogeny-Aware Hierarchical Species Identification with Geographic Priors**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-Coming_Soon-b31b1b.svg)](https://arxiv.org/)

</div>

---

## Overview

PhyloFuse is a deep learning framework for **fine-grained species identification** that jointly performs **hierarchical multi-level taxonomic classification** (10 levels) and **geographic location prediction** from organism photographs. It introduces several novel components including a dual-stage geo-prediction pipeline with Fourier FiLM conditioning, taxonomic prototype contrastive learning (TPCL), and a species range prior (SRP) loss that leverages biological knowledge to improve both classification and geo-prediction accuracy.

Trained and evaluated on the **iNaturalist 2021** dataset (~2.7M training images, 100K validation images, ~10,000 species), PhyloFuse achieves **92.0% species-level top-1 accuracy** on the validation set and **91.5% on the held-out test set**, with a median geographic prediction error of **~765 km** and **96.4% of predictions falling within the species' known geographic range**.

---

## Key Features

- **10-Level Hierarchical Classification** — Simultaneously predicts across the full taxonomic hierarchy: kingdom, phylum, class, order, family, genus, species, supercategory, common name, and specific epithet
- **Dual-Stage Geo-Prediction with Fourier FiLM** — A novel two-stage geographic prediction pipeline where coarse geo-estimates condition visual features via Fourier-encoded FiLM modulation before refined prediction
- **Taxonomic Prototype Contrastive Learning (TPCL)** — Learns EMA-maintained prototype embeddings at species, genus, and family levels with phylogenetically-structured contrastive margins
- **Species Range Prior (SRP)** — A bounded penalty loss that enforces geographic plausibility, plus an inference-time refinement step that adaptively blends predictions toward species centroids
- **Adaptive Per-Level Freezing** — Automatically freezes taxonomy levels that have been "solved" (>98.5% accuracy) to focus capacity on harder levels
- **Auto-Scaling Configuration** — `ScaleConfig` automatically selects batch size, learning rate, head dimensions, and backbone unfreezing strategy based on dataset size
- **Fault-Tolerant Training** — 3-layer checkpointing (local + cloud mirror + mid-epoch) designed for unstable training environments

---

## Architecture

```
Input Image (224x224)
       │
       ▼
┌──────────────────────┐
│  ConvNeXtV2-Base     │  ImageNet-22K FCMAE pretrained
│  (1024-dim features) │  Selective stage unfreezing
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Projection Head     │  Linear(1024→1024) → GELU → LayerNorm
└──────────┬───────────┘
           │
     ┌─────┴──────┐
     │            │
     ▼            ▼
┌─────────┐  ┌───────────────────────┐
│ GeoCell │  │  GeoFourierFiLM       │
│ Head    │  │  (Rough Geo → Fourier │
│ (Rough) │──│   Encoding → FiLM     │──→ Conditioned Features
│         │  │   γ·feat + β)        │
└─────────┘  └───────────┬───────────┘
                         │
                         ▼
                  ┌──────────────┐
                  │  GeoCellHead │
                  │  (Refined)   │
                  └──────────────┘
                         │
     ┌───────────────────┼───────────────────┐
     ▼           ▼           ▼           ▼
┌──────────┐ ┌──────────┐ ... ┌──────────┐ ┌──────────────┐
│ Kingdom  │ │ Phylum   │     │ Species  │ │ Specific     │
│ Head     │ │ Head     │     │ Head     │ │ Epithet Head │
└──────────┘ └──────────┘     └──────────┘ └──────────────┘
     │           ▼               ▼           ▼
     └─────► PhyloProtoBank ◄───────────────┘
             (Species / Genus / Family
              EMA Prototypes, τ=0.99)
```

### Core Components

| Component | Description |
|-----------|-------------|
| **Backbone** | ConvNeXtV2-Base, pretrained on ImageNet-22K via FCMAE fine-tuning (`timm`) |
| **GeoCellHead** | Discretizes the globe into an 18×36 lat/lon grid (648 cells, 10° resolution), predicts cell class + continuous residual offset |
| **GeoFourierFiLM** | Fourier-encodes (L=8) the rough geo-estimate into a conditioning signal that modulates features via FiLM (Feature-wise Linear Modulation) |
| **PhyloProtoBank** | Maintains running EMA prototypes (momentum=0.99) at species, genus, and family levels for contrastive learning |
| **ScalableHead** | Per-level classification heads with configurable hidden dimension and dropout |
| **SpeciesRangePrior** | Computes per-species geographic centroids and 1-σ radii from training data; used for SRP loss and inference-time geo refinement |

---

## Results

### Validation Set (100K images)

| Taxonomic Level | Top-1 Acc | Top-3 Acc | Top-5 Acc | Macro F1 | AUC |
|---|---|---|---|---|---|
| Kingdom | 98.84% | — | — | 98.79% | 99.88% |
| Phylum | 98.44% | 99.86% | 100.00% | 95.68% | 99.88% |
| Class | 97.44% | 99.58% | 99.74% | 95.35% | 99.86% |
| Order | 94.74% | 98.08% | 98.78% | 93.93% | 99.84% |
| Family | 93.66% | 97.34% | 98.34% | 93.37% | 99.91% |
| Genus | 92.54% | 96.82% | 97.64% | 92.47% | 99.92% |
| **Species** | **92.00%** | **96.52%** | **97.38%** | **91.98%** | **99.93%** |
| Supercategory | 98.12% | 99.76% | 99.86% | 96.31% | 99.60% |
| Common Name | 91.82% | 96.50% | 97.42% | 91.78% | 99.93% |
| Specific Epithet | 91.76% | 96.60% | 97.50% | 91.95% | 99.92% |

### Held-Out Test Set (20% of training data, never seen during training)

| Taxonomic Level | Top-1 Acc | Top-3 Acc | Top-5 Acc | Macro F1 | AUC |
|---|---|---|---|---|---|
| Kingdom | 99.08% | — | — | 98.96% | 99.88% |
| Phylum | 98.60% | 99.88% | 99.98% | 97.28% | 99.84% |
| Class | 98.02% | 99.60% | 99.84% | 96.45% | 99.93% |
| Order | 95.20% | 98.04% | 98.84% | 93.70% | 99.93% |
| Family | 93.34% | 97.44% | 98.20% | 92.87% | 99.94% |
| Genus | 92.22% | 96.90% | 97.56% | 92.05% | 99.95% |
| **Species** | **91.52%** | **96.82%** | **97.58%** | **91.49%** | **99.95%** |
| Supercategory | 98.34% | 99.76% | 99.96% | 97.08% | 99.81% |
| Common Name | 91.24% | 96.60% | 97.64% | 91.18% | 99.94% |
| Specific Epithet | 91.54% | 96.52% | 97.70% | 91.56% | 99.95% |

### Geographic Prediction

| Metric | Validation | Test |
|---|---|---|
| Median Error | 768 km | 765 km |
| Mean Error | 1,985 km | 1,991 km |
| In-Range Accuracy | 96.38% | 96.55% |

### Overall Summary (mean across all 10 levels)

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 94.93% | 94.91% |
| Top-3 | 97.90% | 97.95% |
| Top-5 | 98.52% | 98.59% |
| Macro F1 | 94.16% | 94.26% |
| AUC | 99.87% | 99.91% |

---

## Loss Function (PhyloFuseLossV5)

PhyloFuse uses a composite loss with curriculum-scheduled components:

| Component | Weight | Description |
|---|---|---|
| Hierarchical Label Smoothing CE | 1.0 | Species-level cross-entropy with ε=0.05 label smoothing |
| Multi-Level CE | 0.4 × level_weight | Cross-entropy across 7 additional taxonomy levels with per-level weighting |
| Class-Balanced Focal Loss | 0.5 | Inverse-sqrt frequency weighted focal loss (γ=2.0) for long-tail species |
| TPCL (Taxonomic Prototype Contrastive) | 0.3 | Curriculum warmup (epochs 2-6), phylogenetically-structured margins |
| Prototype Inheritance | 0.1 | Aligns species prototypes toward genus prototypes (same curriculum) |
| Geo Loss (Rough) | 0.15 | Cell classification CE + smooth L1 residual (30% weight) |
| Geo Loss (Refined) | 0.35 | Same structure on FiLM-conditioned features (70% weight) |
| SRP Loss | 0.2 | Bounded penalty for geo predictions outside species' known range (curriculum epochs 8-14) |

---

## Training Details

### Hyperparameters (LARGE scale configuration)

| Parameter | Value |
|---|---|
| Epochs | 40 |
| Batch Size | 64 (× 2 grad accum = 128 effective) |
| Optimizer | AdamW (weight decay = 0.01) |
| Learning Rate | 5×10⁻⁵ |
| LR Scheduler | CosineAnnealingWarmRestarts (T₀=10, T_mult=1) |
| SWA | Enabled at epoch 32 (80% of training), SWA LR = 5×10⁻⁶ |
| Gradient Clipping | Max norm = 1.0 |
| Precision | bfloat16 (native on L4 GPU) |
| Image Size | 224 × 224 |
| Mixup / CutMix | 50% probability, α=0.2 |
| Label Smoothing | ε = 0.05 |
| Dropout | Curriculum: 0.1 → 0.35 over training |
| EMA Teacher | Decay = 0.999 (used for model selection) |

### Data Augmentation (Training)

- Random Resized Crop (scale 0.55–1.0)
- Random Horizontal Flip
- Color Jitter (brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)
- Random Grayscale (p=0.05)
- Random Affine (degrees=15, translate=0.1)
- ImageNet normalization

### Data Splits

- **Train**: 80% of `train.json` per species (~2.15M images)
- **Test (Held-out)**: 20% of `train.json` per species (~537K images, never seen during training)
- **Validation**: 100% of `val.json` (100K images, used for model selection and early stopping)

---

## Dataset

[iNaturalist 2021 Competition Dataset](https://www.kaggle.com/c/inaturalist-2021-fgvc8)

- ~2.7M training images, 100K validation images
- ~10,000 species across the tree of life
- COCO-style JSON annotations with taxonomic metadata (kingdom through species) and GPS coordinates
- Images are crowd-sourced photographs of organisms in the wild

### Download

The dataset is publicly available on AWS S3:

```bash
pip install awscli

# Download training images and annotations
aws s3 cp s3://ml-inat-competition-datasets/2021/train.tar.gz . --no-sign-request
aws s3 cp s3://ml-inat-competition-datasets/2021/train.json.tar.gz . --no-sign-request

# Download validation images and annotations
aws s3 cp s3://ml-inat-competition-datasets/2021/val.tar.gz . --no-sign-request
aws s3 cp s3://ml-inat-competition-datasets/2021/val.json.tar.gz . --no-sign-request

# Extract
tar -xzf train.tar.gz
tar -xzf train.json.tar.gz
tar -xzf val.tar.gz
tar -xzf val.json.tar.gz
```

---

## Getting Started

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/PhyloFuse.git
cd PhyloFuse

# Create a conda environment (recommended)
conda create -n phylofuse python=3.10 -y
conda activate phylofuse

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
torch >= 2.0
torchvision
timm >= 0.9
numpy
pandas
Pillow
opencv-python-headless
scikit-learn
tqdm
matplotlib
wandb  # optional, for experiment tracking
safetensors  # optional, for efficient model serialization
```

### Training

```bash
# Train with default LARGE-scale configuration on iNaturalist 2021
python train.py \
    --data_root /path/to/inat2021 \
    --output_dir ./checkpoints \
    --scale large \
    --epochs 40 \
    --batch_size 64 \
    --lr 5e-5 \
    --num_workers 8

# Train with a smaller scale configuration (for debugging or limited GPU memory)
python train.py \
    --data_root /path/to/inat2021 \
    --output_dir ./checkpoints \
    --scale small \
    --epochs 20
```

### Evaluation

```bash
# Run full evaluation (classification + geo metrics)
python evaluate.py \
    --checkpoint ./checkpoints/best.pt \
    --data_root /path/to/inat2021 \
    --output_dir ./eval_results \
    --split val
```

### Inference

```python
import torch
from model import ScalablePhyloFuse

# Load model
model = ScalablePhyloFuse.load_from_checkpoint("checkpoints/best.pt")
model.eval()

# Predict
with torch.no_grad():
    output = model(image_tensor)
    # output['hier_logits']  → dict of logits per taxonomy level
    # output['geo_pred']     → (latitude, longitude) prediction
    # output['refined_geo']  → SRP-refined geographic prediction
```

---

## Project Structure

```
PhyloFuse/
├── README.md
├── requirements.txt
├── train.py                     # Main training script
├── evaluate.py                  # Evaluation script with full metric suite
├── model.py                     # ScalablePhyloFuse model definition
├── dataset.py                   # iNatDataset, data loading, and splits
├── losses.py                    # PhyloFuseLossV5, GeoCellLoss, TPCL
├── geo.py                       # GeoCellizer, GeoCellHead, GeoFourierFiLM, SpeciesRangePrior
├── proto.py                     # PhyloProtoBank (EMA prototype bank)
├── utils.py                     # ScaleConfig, CheckpointManager, EMA, metrics
├── notebooks/
│   └── 2_7M_100k_Final_Architecture_Training.ipynb   # Full training notebook
├── eval/                        # Evaluation outputs
│   ├── final_eval_metrics.json
│   ├── test_eval_metrics.json
│   ├── overall_summary_metrics.csv
│   ├── training_curves.png
│   ├── metric_plots/
│   ├── confusion_matrices/
│   ├── roc_curves/
│   └── best_worst_classes/
└── checkpoints/                  # Model checkpoints (not included in repo)
```

---

## Key Techniques

<details>
<summary><strong>Fourier FiLM Geo-Conditioning</strong></summary>

Geographic location is predicted in two stages. The first (rough) stage produces a soft geo-estimate which is then Fourier-encoded (L=8 frequency bands) and passed through an MLP to produce FiLM parameters (γ, β) that modulate the visual feature vector. This conditioned representation is used for both refined geo-prediction and hierarchical classification, allowing the model to leverage location as a soft prior without concatenating coordinates.

</details>

<details>
<summary><strong>Taxonomic Prototype Contrastive Learning (TPCL)</strong></summary>

An EMA-maintained bank of prototype vectors at species, genus, and family levels provides anchor points for contrastive learning. The loss uses a structured weight matrix W where pull-back margins depend on phylogenetic distance: same-genus pairs (0.3), same-family (0.6), and cross-family (1.0). A curriculum schedule gradually activates this loss over epochs 2-6 to avoid destabilizing early training.

</details>

<details>
<summary><strong>Species Range Prior (SRP)</strong></summary>

Per-species geographic ranges are estimated from training data as centroid + 1-σ haversine radius. During training, a bounded penalty (CLAMP_EXCESS=5.0) discourages geo-predictions far outside the known range. At inference, a sigmoid-blended refinement step adaptively pulls geo-predictions toward the predicted species' centroid (max blend weight 0.6), significantly improving range plausibility from ~85% to >96%.

</details>

<details>
<summary><strong>Adaptive Per-Level Freezing</strong></summary>

A `PerLevelFreezeController` tracks exponential moving average accuracy per taxonomy level. Once a level reaches 98.5% accuracy, its classification head is frozen to save computation and prevent overfitting. A 3% drop threshold allows unfreezing if performance degrades. Coarse levels (kingdom, phylum) typically freeze within the first few epochs.

</details>

---

## Citation

If you find PhyloFuse useful in your research, please consider citing:

```bibtex
@misc{phylofuse2025,
  title   = {PhyloFuse: Phylogeny-Aware Hierarchical Species Identification with Geographic Priors},
  author  = {Your Name},
  year    = {2025},
  note    = {Work in progress}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [iNaturalist](https://www.inaturalist.org/) and the [iNaturalist 2021 FGVC8 competition](https://www.kaggle.com/c/inaturalist-2021-fgvc8) for the dataset
- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained ConvNeXtV2 models
- [PyTorch](https://pytorch.org/) for the deep learning framework
