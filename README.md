# SpectralFormer — Hyperspectral Image Classification with Transformers

> A PyTorch implementation of **SpectralFormer** from the IEEE TGRS 2022 paper:  
> *"SpectralFormer: Rethinking Hyperspectral Image Classification With Transformers"*  
> Hong et al., IEEE Transactions on Geoscience and Remote Sensing, Vol. 60, 2022.

>  **Course Project** — CE 712: Digital Image Processing of Remotely Sensed Data

---

## 📌 Overview

Hyperspectral (HS) images contain hundreds of narrow spectral bands that capture fine-grained material signatures — far beyond what RGB images can express. Classical CNNs excel at spatial feature extraction but struggle to model the **sequential, spectral structure** of hyperspectral data.

**SpectralFormer** addresses this by rethinking HS classification from a sequence-data perspective. Built on the Vision Transformer (ViT) backbone, it introduces two novel modules:

- **GSE (Groupwise Spectral Embedding)** — learns locally contextual spectral representations from *neighboring bands* instead of treating each band independently.
- **CAF (Cross-Layer Adaptive Fusion)** — propagates "memory"-like features across transformer layers via a learnable middle-range skip connection, reducing information loss with depth.

---

## Architecture

```
Spectral Signature (pixel or patch)
        │
        ▼
┌───────────────────────────┐
│  Groupwise Spectral       │  ← GSE: Conv1D over neighboring bands
│  Embedding (GSE)          │
└───────────────┬───────────┘
                │ + Positional Embedding + [CLS] token
                ▼
┌───────────────────────────┐
│  Transformer Encoder 1    │
└───────────────┬───────────┘
                │ ──────────────────────────────────┐
                ▼                                   │ (CAF skip)
┌───────────────────────────┐                       │
│  Transformer Encoder 2    │                       │
└───────────────┬───────────┘                       │
                ▼                                   │
┌───────────────────────────┐                       │
│  Transformer Encoder 3    │◄──────────────────────┘
│  + CAF Fusion             │  ← Adaptively fuses layer l and l-2
└───────────────┬───────────┘
                │  (repeated for depth=5 encoders)
                ▼
┌───────────────────────────┐
│  MLP Classification Head  │
└───────────────┬───────────┘
                ▼
          Class Prediction
```

---

## 📂 Repository Structure

```
.
├── code.ipynb      # Full implementation: data loading, model, training, evaluation
└── README.md
```

> ⚠️ **Datasets are not included** in this repository due to file size. See the [Data Setup](#-data-setup) section below.

---

## 📦 Data Setup

The notebook expects `.mat` dataset files to be placed in a `./data/` directory (which you create locally):

```
./data/
├── IndianPine.mat        # Indian Pines — 145×145px, 200 bands, 16 classes
├── Pavia.mat             # Pavia University — 610×340px, 103 bands, 9 classes
├── Houston.mat           # Houston 2013 — 349×1905px, 144 bands, 15 classes
└── AVIRIS_colormap.mat   # Colormap for classification map visualization
```

Download the datasets from:
- 🔗 [Official SpectralFormer Repository](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer)

---

## ⚙️ Configuration

All key hyperparameters are centralized in the `Config` class inside the notebook:

| Parameter | Default | Description |
|---|---|---|
| `dataset` | `'Indian'` | Dataset: `'Indian'`, `'Pavia'`, or `'Houston'` |
| `mode` | `'CAF'` | Model variant: `'ViT'` (baseline) or `'CAF'` (SpectralFormer) |
| `patches` | `7` | Spatial patch size (7×7) |
| `band_patches` | `3` | Number of neighboring bands for GSE |
| `epoches` | `300` | Training epochs (300 for Indian Pines, 600 for others) |
| `learning_rate` | `5e-4` | Initial learning rate (Adam optimizer) |
| `gamma` | `0.9` | LR decay factor per epoch-tenth |
| `weight_decay` | `5e-3` | L2 regularization for patchwise mode |
| `batch_size` | `64` | Mini-batch size |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SirCoolerArc/SpectralFormer.git
cd SpectralFormer
```

### 2. Install dependencies

```bash
pip install torch torchvision scipy numpy matplotlib scikit-learn einops jupyter
```

> The notebook auto-detects your hardware and uses **CUDA**, **Apple MPS**, or **CPU** accordingly.

### 3. Prepare data

Create a `./data/` folder and place the downloaded `.mat` files inside it (see [Data Setup](#-data-setup)).

### 4. Run the notebook

```bash
jupyter notebook code.ipynb
```

Run all cells sequentially. The notebook walks through:

1. **Imports & device setup** — auto-selects CUDA / MPS / CPU
2. **Configuration** — all hyperparameters in one place
3. **Data preprocessing** — mirror padding, patch extraction, min-max normalization
4. **Model definition** — GSE + Transformer Encoders + CAF + MLP Head
5. **Training loop** — with periodic validation every `test_freq` epochs
6. **Evaluation** — OA, AA, and Kappa coefficient
7. **Classification map** — full-scene inference, visualization, and `.mat` export

---

## 🧠 Key Modules

### Groupwise Spectral Embedding (GSE)

Instead of projecting each band independently (as in standard ViT), GSE uses a **1D convolution** with a kernel spanning neighboring bands to capture locally continuous spectral absorption patterns.

```python
self.gse = nn.Conv1d(
    in_channels=in_dim,
    out_channels=embed_dim,
    kernel_size=neighbors,   # e.g., 3 neighboring bands
    padding=neighbors // 2   # same-padding preserves sequence length
)
```

### Cross-Layer Adaptive Fusion (CAF)

CAF introduces a **middle-range skip connection** that skips one encoder block (connecting layer *l−2* to layer *l*). A learnable linear projection adaptively weights the fusion:

```python
def forward(self, x_current, x_prev):
    combined = torch.cat([x_current, x_prev], dim=-1)
    fused = self.fusion(combined)   # Linear(dim*2, dim)
    return self.norm(fused)
```

This strikes a balance between ResNet-style short connections (limited memory) and U-Net-style long connections (semantic mismatch).

---

## 📊 Results on Indian Pines

| Model | OA (%) | AA (%) | κ |
|---|---|---|---|
| KNN | 59.17 | 63.90 | 0.5395 |
| SVM | 72.36 | 83.16 | 0.6888 |
| 1-D CNN | 70.43 | 79.60 | 0.6642 |
| 2-D CNN | 75.89 | 86.64 | 0.7281 |
| RNN | 70.66 | 76.37 | 0.6673 |
| miniGCN | 75.11 | 78.03 | 0.7164 |
| Transformer (ViT) | 71.86 | 78.97 | 0.6804 |
| **SpectralFormer (pixel)** | **78.55** | **84.68** | **0.7554** |
| **SpectralFormer (patch)** | **81.76** | **87.81** | **0.7919** |

*Results from Table VIII of the original paper.*

---

## 📖 Citation

```bibtex
@article{hong2022spectralformer,
  title   = {SpectralFormer: Rethinking Hyperspectral Image Classification With Transformers},
  author  = {Hong, Danfeng and Han, Zhu and Yao, Jing and Gao, Lianru and Zhang, Bing and Plaza, Antonio and Chanussot, Jocelyn},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {60},
  pages   = {1--15},
  year    = {2022},
  doi     = {10.1109/TGRS.2021.3130716}
}
```

---

## 🔗 References

- Original Paper: [IEEE Xplore](https://ieeexplore.ieee.org/document/9627165)
- Official Code: [danfenghong/IEEE_TGRS_SpectralFormer](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer)
- Vision Transformer (ViT): [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)
- Attention Is All You Need: [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
