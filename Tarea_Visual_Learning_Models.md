# DS5343 - Data Visualization
**University of Engineering and Technology**  
**Instructor:** Germain Garcia-Zanabria  
**Date:** June 17, 2026

# Assignment: Visual Learning Models

## Goal

Design a visualization that reveals how a neural network learns during training.

The visualization should clearly represent the evolution of the neural network across:

- **Epochs** (training evolution)
- **Layers** (representation evolution)

Your visualization must also include **interaction** and **animation**, following the visualization mantra:

> **Overview first, zoom/filter, then details on demand.**

The project should explore relationships between high-dimensional representations learned by Artificial Neural Networks (ANNs), including how hidden-layer representations evolve during training.

---

# Tasks

Build **two visualizations**.

## T1 — Inter-Epoch Evolution

Explore the relationships between multidimensional projections of observations learned by an ANN across **different epochs**.

Goal:

- Show how representations evolve during training.
- Compare early, intermediate, and late epochs.

---

## T2 — Inter-Layer Evolution

Explore the relationships between multidimensional projections of observations learned by an ANN across **different hidden layers**.

Goal:

- Show how feature representations change from shallow to deep layers.
- Compare different layers of the trained network.

---

# Dataset

Choose one of the following image classification datasets:

- MNIST (handwritten digits)
- SVHN (street house numbers)
- CIFAR-10 (object photographs)

You may also choose a similar image classification dataset.

---

# Required Workflow

1. Choose a dataset.
2. Train an ANN classifier.
3. Extract hidden-layer activations:
   - Before training
   - During training
   - After training
4. Use a subset of observations (e.g., 1000 test samples).
5. Apply a dimensionality reduction method:
   - t-SNE (recommended)
   - or another suitable method
6. Create 2D scatterplots.
7. Color samples according to their true class labels.
8. Compare:
   - Different epochs
   - Different layers
9. Visualize the evolution:
   - Inter-epoch (T1)
   - Inter-layer (T2)

The reference paper uses **Trail Bundling** for inter-layer evolution.

---

# Interaction Requirements

The visualization **must** include interaction and animation.

Examples:

- mouseenter
- mouseover
- mouseclick
- transitions
- animations
- highlighting
- filtering

---

# Evaluation Focus

The instructor will evaluate:

- Clarity
- Analytical insight
- Design rationale
- Technical accuracy
- Task completion
- Interaction
- Animation

---

# Additional Notes

- The visualization **must be implemented using D3.js**.
- Other visualization libraries are **not allowed**.
- Using multiple datasets may improve the final grade.
- The effectiveness of the dimensionality reduction will be judged qualitatively (cluster separation, class organization, etc.).

---

# Deliverables

Submit a single ZIP file containing:

- Flask application
- Data files

You are also required to present the project in class.

Failure to present results in **no grade**.

---

# AI Policy

AI assistance **is allowed** for this assignment.

# Visual Learning Models — Grading Rubric

| Criterion | Excellent | Points |
|-----------|-----------|-------:|
| **Clarity of Visualization, Interaction and Animation** | Visualization is extremely clear and easy to interpret. Class clusters, epoch/layer differences, and trajectories are immediately understandable. Visual hierarchy, legends, colors, and layouts are highly effective. | **4 pts** |
| **Analytical Insight** | Provides strong insights into how representations evolve across epochs and layers. Clear identification of cluster formation, separation, structural patterns, and model learning behavior. | **4 pts** |
| **Design Rationale** | All design choices (colors, projection method, transitions, class encoding, layout, interaction triggers) are well justified and aligned with the visualization mantra ("overview first, zoom/filter, details on demand"). Decisions are clearly explained. | **4 pts** |
| **Completion of Tasks T1 & T2** | Both required tasks are fully completed.<br><br>**T1:** Clear epoch-based evolution (inter-epoch).<br>**T2:** Clear layer-based evolution (inter-layer).<br>Visualizations correctly show comparisons and transformations throughout training. | **8 pts** |

## Total Score

**20 points**
