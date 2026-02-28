# Graph-Based Movie Recommendation System

A step-by-step exploration of Graph Neural Networks for movie recommendation, progressing from a zero-ML baseline to a ranking-optimized GraphSAGE model. Each notebook isolates a single design choice, making it clear what drives improvement.

**Dataset:** [MovieLens-Small](https://grouplens.org/datasets/movielens/) (609 users, 6,298 movies, 48,580 positive interactions)

**Core Task:** Link prediction on a bipartite user-movie graph using per-movie sentence-transformer embeddings (384-dim).

## Results

| # | Notebook | Test AUC | NDCG@10 | Hit@10 |
|---|----------|----------|---------|--------|
| 01 | Cosine similarity baseline (no ML) | 0.7561 | 0.0145 | 0.0944 |
| 02 | MLP + dot product (no graph) | 0.8554 | 0.0576 | 0.2500 |
| 03 | 1-layer GraphSAGE | 0.8995 | 0.0204 | 0.0769 |
| 06 | + Regularization (dropout) | 0.9042 | 0.0631 | 0.3059 |
| 07 | + LR scheduling + early stopping | 0.9119 | 0.0723 | 0.3392 |
| 08 | + BPR ranking loss | **0.9142** | **0.0922** | **0.3934** |

## Notebooks

### 01 — Baseline (No Learning)
Computes user embeddings as the mean of their rated movies' sentence-transformer features and ranks by cosine similarity. Establishes the floor any learned model must beat.

### 02 — MLP + Dot Product
Trains a 2-layer MLP with learnable user embeddings, ignoring graph structure entirely. Demonstrates the impact of learning vs. raw features.

### 03 — Single-Layer GraphSAGE
Introduces neighbor aggregation (1-hop message passing) via SAGEConv on a heterogeneous graph. Quantifies the benefit of graph structure — users now "see" movies their neighbors rated.

### 04 — Two-Layer GraphSAGE
Stacks a second GNN layer to capture 2-hop neighborhoods (128 -> 64 channels). Tests whether deeper networks capture richer patterns.

### 06 — Regularization Analysis
Ablates dropout and weight decay on a 2-layer model. Tests four configurations: no regularization, dropout only, weight decay only, and both combined. Dropout alone proves most effective.

### 07 — Final GraphSAGE
Combines all learnings: 2-layer GraphSAGE, Adam optimizer, dropout(0.3), ReduceLROnPlateau scheduler, and early stopping. Achieves 0.91 AUC but reveals that ranking metrics (NDCG) remain modest under BCE loss.

### 08 — Ranking Improvements
Addresses the AUC-ranking gap with ranking-specific techniques:
- **BPR loss** — directly optimizes relative item ordering (+27% NDCG over notebook 07)
- **L2-normalized embeddings** with increased negative sampling ratio
- **Curriculum learning** with hard negative mining

BPR loss alone delivers the best overall results.

## Architecture

```
User ID → Embedding(609, 64)          Movie Features (384-dim) → Linear(384, 64)
                    ↓                                    ↓
              SAGEConv Layer 1 (heterogeneous) → 128-dim
                                 ↓
                            Dropout(0.3)
                                 ↓
              SAGEConv Layer 2 (heterogeneous) → 64-dim
                                 ↓
                    Dot-product edge decoder → logit
```

~129k parameters | Adam (lr=0.001, weight_decay=1e-4) | BPR or BCE loss

## Key Takeaways

- **Graph structure** provides the single largest improvement (+0.14 AUC over non-graph MLP)
- **Regularization** (dropout) is critical on small datasets to prevent overfitting
- **Loss function** matters most for ranking — BPR directly optimizes what users care about (relative item order) while BCE only optimizes classification accuracy
- **Depth** has diminishing returns — 2 layers help slightly, but risk over-smoothing

## Project Structure

```
├── 01_baseline_no_gnn.ipynb       # Cosine similarity baseline
├── 02_mlp_dot_product.ipynb       # MLP without graph structure
├── 03_single_layer_sage.ipynb     # 1-layer GraphSAGE
├── 04_two_layer_sage.ipynb        # 2-layer GraphSAGE
├── 06_regularization.ipynb        # Dropout & weight decay ablation
├── 07_final_graphsage.ipynb       # Combined best practices
├── 08_ranking_improvements.ipynb  # BPR loss & hard negative mining
├── data/
│   └── ml-latest-small/           # MovieLens dataset (auto-downloaded)
├── results/                       # Saved metrics (JSON) per experiment
├── utils/
│   ├── data.py                    # Data loading, feature generation, graph construction
│   ├── metrics.py                 # AUC, AP, Hit@K, NDCG@K, plotting
│   └── training.py                # Training loops, history tracking
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

The MovieLens dataset is downloaded automatically on first run. Movie features are generated using the `all-MiniLM-L6-v2` sentence-transformer model.

## Tech Stack

- **PyTorch** + **PyTorch Geometric** — GNN framework
- **Sentence-Transformers** — movie feature embeddings
- **scikit-learn** — evaluation metrics
- **Comet ML** — experiment tracking
- **Matplotlib** — training curve visualization
