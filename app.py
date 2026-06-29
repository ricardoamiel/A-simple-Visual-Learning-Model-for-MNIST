"""
app.py — Flask Backend for Visual Learning Models
DS5343 - Data Visualization | UTEC
Instructor: Germain Garcia-Zanabria

ML Pipeline:
  1. Load sklearn.datasets.load_digits (8×8 images, classes 0–3, ~712 samples)
  2. Train MLP(128→64→32) independently at 4 epoch checkpoints
  3. Extract hidden-layer activations via manual forward-pass at each checkpoint
  4. Reduce each (epoch, layer) activation matrix to 2D via t-SNE
  5. Compute per-point silhouette score and k-NN purity in 2D projection space
  6. Cache the full dataset at startup; serve via /api/data as JSON

Shneiderman mantra contract:
  - /api/data  → full 1000-point payload for Overview scatterplot
  - projections per (epoch, layer) → enables Zoom/Filter transitions
  - metrics, image_matrix, predicted_label → Details-on-demand right panel
"""

import numpy as np
from flask import Flask, jsonify, render_template
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# ── Configuration ───────────────────────────────────────────────────────────────
SEED           = 42
TARGET_CLASSES = [0, 1, 2, 3]
CLASS_LABELS   = ["Digit 0", "Digit 1", "Digit 2", "Digit 3"]
EPOCHS         = ["epoch_0", "epoch_10", "epoch_50", "epoch_100"]
EPOCH_ITERS    = {"epoch_0": 1, "epoch_10": 10, "epoch_50": 50, "epoch_100": 100}
LAYERS         = ["layer_1", "layer_2", "layer_3"]
LAYER_SIZES    = (128, 64, 32)

np.random.seed(SEED)


# ── Data loading ────────────────────────────────────────────────────────────────

def load_data():
    """Return features, integer labels, and raw images for classes 0–3."""
    digits = load_digits()
    mask   = np.isin(digits.target, TARGET_CLASSES)
    X      = digits.data[mask].astype(np.float64) / 16.0   # normalise 0–16 → 0–1
    y      = digits.target[mask].astype(int)
    imgs   = digits.images[mask]                             # shape (N, 8, 8), values 0–16
    print(f"  Loaded {len(X)} samples  |  classes: {np.unique(y).tolist()}")
    return X, y, imgs


# ── MLP training ────────────────────────────────────────────────────────────────

def train_mlp(X, y, n_iter: int) -> MLPClassifier:
    """Train a fresh MLP for exactly n_iter epochs, returning fitted estimator."""
    clf = MLPClassifier(
        hidden_layer_sizes=LAYER_SIZES,
        activation="relu",
        solver="adam",
        max_iter=n_iter,
        random_state=SEED,
        early_stopping=False,
        # prevent convergence-plateau early stop within our budget
        n_iter_no_change=n_iter + 200,
        tol=1e-8,
    )
    clf.fit(X, y)
    return clf


# ── Activation extraction ───────────────────────────────────────────────────────

def get_hidden_activations(mlp: MLPClassifier, X: np.ndarray) -> list:
    """
    Manual ReLU forward-pass through the three hidden layers.
    Returns [N×128, N×64, N×32] activation matrices (one per hidden layer).
    """
    h = X.copy()
    activations = []
    # coefs_[:-1] = 3 weight matrices connecting input→L1, L1→L2, L2→L3
    for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        h = np.maximum(0.0, h @ W + b)
        activations.append(h.copy())
    return activations


# ── Dimensionality reduction ────────────────────────────────────────────────────

def tsne_2d(act: np.ndarray) -> np.ndarray:
    """Standard-scale activations and project to 2D with t-SNE."""
    X_sc = StandardScaler().fit_transform(act)
    emb  = TSNE(
        n_components=2,
        perplexity=min(30, len(act) // 5),
        max_iter=300,
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    ).fit_transform(X_sc)
    return emb   # shape (N, 2)


# ── Interpretability metrics ────────────────────────────────────────────────────

def knn_purity_scores(emb: np.ndarray, y: np.ndarray, k: int = 5) -> list:
    """Per-point fraction of k nearest neighbours sharing the true label."""
    nn     = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(emb)
    _, idx = nn.kneighbors(emb)
    return [float(np.mean(y[idx[i, 1:]] == y[i])) for i in range(len(y))]


def silhouette_scores(emb: np.ndarray, y: np.ndarray) -> list:
    """Per-point silhouette score in the 2D projection space."""
    try:
        return silhouette_samples(emb, y).tolist()
    except Exception:
        return [0.0] * len(y)


# ── Dataset builder ─────────────────────────────────────────────────────────────

def build_dataset():
    print("⏳  Loading digit images …")
    X, y, imgs = load_data()
    N = len(X)

    # ── Train one MLP per epoch checkpoint ─────────────────────────────────
    print("⏳  Training MLP at each epoch checkpoint …")
    mlps: dict[str, MLPClassifier] = {}
    for ek, n_iter in EPOCH_ITERS.items():
        print(f"     {ek}  ({n_iter} iterations) …")
        mlps[ek] = train_mlp(X, y, n_iter)

    # ── Extract activations + run t-SNE for every (epoch, layer) pair ──────
    print("⏳  Running 12 t-SNE projections (4 epochs × 3 layers) …")
    tsne_emb: dict = {}
    sil_scores: dict = {}
    knn_scores: dict = {}

    for ek, mlp in mlps.items():
        acts = get_hidden_activations(mlp, X)       # [N×128, N×64, N×32]
        for li, lk in enumerate(LAYERS):
            print(f"     t-SNE  {ek} / {lk} …")
            emb = tsne_2d(acts[li])
            tsne_emb[(ek, lk)]  = emb
            sil_scores[(ek, lk)] = silhouette_scores(emb, y)
            knn_scores[(ek, lk)] = knn_purity_scores(emb, y)

    # ── Epoch-level predictions ─────────────────────────────────────────────
    preds = {ek: mlp.predict(X) for ek, mlp in mlps.items()}

    # ── Assemble per-sample records ─────────────────────────────────────────
    print("⏳  Assembling JSON records …")
    dataset = []
    for i in range(N):
        true_label = CLASS_LABELS[int(y[i])]

        predicted_label = {
            ek: CLASS_LABELS[int(preds[ek][i])] for ek in EPOCHS
        }

        projections: dict = {}
        metrics: dict = {}
        for ek in EPOCHS:
            for lk in LAYERS:
                key = f"{ek}_{lk}"
                e   = tsne_emb[(ek, lk)]
                projections[key] = [
                    round(float(e[i, 0]), 4),
                    round(float(e[i, 1]), 4),
                ]
                metrics[key] = {
                    "silhouette_score": round(float(sil_scores[(ek, lk)][i]), 4),
                    "knn_purity":       round(float(knn_scores[(ek, lk)][i]), 4),
                }

        # Raw 8×8 pixel array normalised to [0, 1] for the right-panel heatmap
        image_matrix = [round(float(v) / 16.0, 3) for v in imgs[i].flatten()]

        dataset.append({
            "id":              i,
            "true_label":      true_label,
            "predicted_label": predicted_label,
            "projections":     projections,
            "metrics":         metrics,
            "image_matrix":    image_matrix,
        })

    print(f"✅  Dataset complete — {N} samples, 12 projection views.")
    return dataset, N


# ── Startup (runs once; results cached in memory) ───────────────────────────────
DATASET, N_SAMPLES = build_dataset()


# ── Routes ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    """Full dataset: 1 JSON array of N sample objects."""
    return jsonify(DATASET)


@app.route("/api/meta")
def api_meta():
    """Lightweight metadata so the frontend knows available epochs / layers."""
    return jsonify({
        "epochs":    EPOCHS,
        "layers":    LAYERS,
        "classes":   CLASS_LABELS,
        "n_samples": N_SAMPLES,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
