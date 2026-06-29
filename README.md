# Visual Learning Models — ANN Representation Inspector

Interactive dashboard that visualises how a Multi-Layer Perceptron learns to separate MNIST handwritten digits across training epochs and hidden layers, following **Ben Shneiderman's mantra**: *Overview first → Zoom/Filter → Details on demand.*

---

### Layer Snapshots

| Image | Preview |
|---|---|
| `0_epoch_layer1_1.png` | ![Epoch 0, Layer 1 - View 1](imgs/0_epoch_layer1_1.png) |
| `0_epoch_layer1_2.png` | ![Epoch 0, Layer 1 - View 2](imgs/0_epoch_layer1_2.png) |
| `0_epoch_layer2.png` | ![Epoch 0, Layer 2](imgs/0_epoch_layer2.png) |
| `0_epoch_layer3.png` | ![Epoch 0, Layer 3](imgs/0_epoch_layer3.png) |
| `10_epoch_layer3.png` | ![Epoch 10, Layer 3](imgs/10_epoch_layer3.png) |
| `50_epoch_layer3.png` | ![Epoch 50, Layer 3](imgs/50_epoch_layer3.png) |
| `100_epoch_layer3.png` | ![Epoch 100, Layer 3](imgs/100_epoch_layer3.png) |
| `10_epoch_misclasified.png` | ![Epoch 10 Misclassified](imgs/10_epoch_misclasified.png) |

## Quick Start

```bash
pip install flask scikit-learn numpy
python app.py
# Open http://localhost:5000 after the ~60 s ML pipeline completes
```

The ML pipeline runs **once at startup** (training 4 MLP checkpoints + 12 t-SNE projections). All page loads after that are instant.

---

## Architecture

```
VisualLearningModels/
├── app.py                   # Flask server + real ML pipeline
├── templates/index.html     # Three-column DOM layout
├── static/
│   ├── css/style.css        # Strict light-mode design system
│   └── js/main.js           # D3.js v7 interactive logic
└── README.md
```

### Backend Pipeline (`app.py`)

| Stage | Implementation | Detail |
|---|---|---|
| Data | `sklearn.datasets.load_digits` | Classes 0–3, ~712 real digit samples, native 8×8 images |
| Model | `MLPClassifier(128→64→32, ReLU, Adam)` | 4 independent models trained to different epoch budgets |
| Checkpoints | `max_iter ∈ {1, 10, 50, 100}` | Fresh random seed per model for clean comparison |
| Activations | Manual ReLU forward-pass via `coefs_` | Layer 1 (N×128), Layer 2 (N×64), Layer 3 (N×32) |
| Projection | `TSNE(n_components=2, init='pca', n_iter=300)` | 12 runs (4 epochs × 3 layers); StandardScaler applied first |
| Silhouette | `sklearn.metrics.silhouette_samples` | Per-point score computed in 2D projection space |
| k-NN Purity | `NearestNeighbors(k=5)` | Fraction of 5 nearest neighbours sharing the true label |

---

## Shneiderman Mantra Implementation

### 1 — Overview
- **Main scatterplot**: all points rendered simultaneously, colour-coded by true digit label (`d3.schemeCategory10`), white canvas background for maximum contrast.
- **Small-multiples strip**: four miniature epoch views at the bottom for at-a-glance cluster evolution across training.
- **Global metric chips** (header): live Accuracy, mean Silhouette, and Cohesion for the active (epoch, layer) view.

### 2 — Zoom / Filter
- **d3.zoom**: scroll-wheel + drag with `scaleExtent([0.4, 24])`; axes rescale via `transform.rescaleX/Y`. Reset button restores identity transform.
- **Legend class isolation**: clicking a digit tag fades all other classes to `opacity: 0.08`, highlighting structural overlap or clean separation.
- **Misclassification overlay**: pulsing red rings (`stroke: #DC3545`) mark every sample where `predicted ≠ true` at the current epoch; correctly-classified points dim to `opacity: 0.06`.
- **Epoch trails**: Catmull-Rom splines trace per-class centroid movement across all four epochs, making the learning trajectory explicit.

### 3 — Details on Demand
- **k-NN neighbourhood links**: on *every* `mouseover`, D3 draws 5 line segments to the nearest neighbours — green solid (same class) or red dashed (cross-class). "Sticky KNN Links" toggle keeps them after mouseout.
- **8×8 grayscale heatmap**: right panel renders the raw MNIST digit image with a staggered per-cell fade-in transition.
- **Metric bars**: live Silhouette and k-NN Purity for the hovered point.
- **Prediction timeline**: full per-epoch prediction history for the selected sample.

---

## Task T1 — Inter-Epoch Evolution
**Panel**: Left → *Epoch Evolution* section.

| Control | Behaviour |
|---|---|
| Epoch buttons (0 / 10 / 50 / 100) | Morphs all dots via `d3.transition().duration(1000).ease(d3.easeCubicInOut)` |
| **▶ Play** | Steps through epochs at 1.6 s intervals (transition completes within step gap) |
| **⏸ Pause** | Halts playback |
| **⏭ Step** | Advances one epoch |

**Analytical insight**: dispersed, overlapping clouds at epoch 0 crystallise into tight, linearly-separable clusters by epoch 100, confirming the MLP has learned discriminative representations.

## Task T2 — Inter-Layer Evolution
**Panel**: Left → *Layer Architecture* section.

A vertical node-link SVG diagram (`Input → L1 → L2 → L3`) with clickable hidden-layer nodes. Clicking `Lk` calls `updateScatterplot(animate=true)`, morphing the main plot to that layer's t-SNE projection with the same 1 s ease transition.

**Observed pattern**:
- **Layer 1** (128-d) — coarse, partially entangled clusters
- **Layer 2** (64-d) — intermediate cluster quality
- **Layer 3** (32-d) — sharpest separation; deepest abstract features produce the clearest class boundaries

This matches the finding in Rauber et al. (2017) that deeper MLP layers progressively disentangle class representations.

## References

1. Shneiderman, B. (1996). The eyes have it: A task by data type taxonomy for information visualizations. *IEEE Symposium on Visual Languages*.
2. Rauber, P. E., Fadel, S., Falcão, A., & Telea, A. (2017). Visualizing the hidden activity of artificial neural networks. *IEEE TVCG*, 23(1), 101–110.
3. Van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9, 2579–2605.
