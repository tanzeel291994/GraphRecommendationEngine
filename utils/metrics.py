"""Shared evaluation metrics and plotting utilities."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
import json
import os


RESULTS_DIR = "results"


@torch.no_grad()
def evaluate_link_prediction(pred, target):
    """Compute AUC and AP from raw predictions and binary targets.

    Args:
        pred: tensor of raw logits (before sigmoid)
        target: tensor of binary labels (0 or 1)

    Returns:
        dict with 'auc' and 'ap'
    """
    pred_np = pred.sigmoid().cpu().numpy()
    target_np = target.cpu().numpy()

    auc = roc_auc_score(target_np, pred_np)
    ap = average_precision_score(target_np, pred_np)

    return {'auc': auc, 'ap': ap}


@torch.no_grad()
def compute_ranking_metrics(user_embs, movie_embs, test_data, train_data, k=10):
    """Compute Hit@K and NDCG@K on test positive edges.

    Args:
        user_embs: tensor (num_users, dim)
        movie_embs: tensor (num_movies, dim)
        test_data: HeteroData with test edges
        train_data: HeteroData with train edges (to exclude seen movies)
        k: top-K for ranking metrics

    Returns:
        dict with 'hit@k' and 'ndcg@k'
    """
    test_edge_label_index = test_data['user', 'rates', 'movie'].edge_label_index
    test_edge_label = test_data['user', 'rates', 'movie'].edge_label
    pos_mask = test_edge_label == 1
    pos_edges = test_edge_label_index[:, pos_mask]

    train_edge_index = train_data['user', 'rates', 'movie'].edge_index

    # Build set of training edges per user
    train_seen = {}
    for u, m in zip(train_edge_index[0].cpu().tolist(), train_edge_index[1].cpu().tolist()):
        train_seen.setdefault(u, set()).add(m)

    hits = 0
    ndcg_sum = 0
    n_eval = 0

    # Group test edges by user
    test_user_movies = {}
    for u, m in zip(pos_edges[0].cpu().tolist(), pos_edges[1].cpu().tolist()):
        test_user_movies.setdefault(u, []).append(m)

    for user_idx, true_movies in test_user_movies.items():
        scores = (user_embs[user_idx] * movie_embs).sum(dim=-1)

        seen = train_seen.get(user_idx, set())
        for m in seen:
            scores[m] = float('-inf')

        _, top_k_idx = torch.topk(scores, k)
        top_k_set = set(top_k_idx.cpu().tolist())

        hit = len(top_k_set & set(true_movies)) > 0
        hits += int(hit)

        dcg = 0
        for rank, m_idx in enumerate(top_k_idx.cpu().tolist()):
            if m_idx in true_movies:
                dcg += 1.0 / np.log2(rank + 2)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(true_movies), k)))
        ndcg_sum += dcg / idcg if idcg > 0 else 0
        n_eval += 1

    return {f'hit@{k}': hits / n_eval, f'ndcg@{k}': ndcg_sum / n_eval}


def plot_training_curves(histories, labels, title="Training Curves"):
    """Plot loss and validation AUC curves for one or more training runs.

    Args:
        histories: list of TrainingHistory objects (or list of dicts with 'train_loss', 'val_auc')
        labels: list of string labels for each run
        title: plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for hist, label in zip(histories, labels):
        if hasattr(hist, 'train_losses'):
            losses = hist.train_losses
            val_aucs = hist.val_aucs
        else:
            losses = hist['train_loss']
            val_aucs = hist['val_auc']

        epochs = range(1, len(losses) + 1)
        ax1.plot(epochs, losses, label=label, linewidth=1.5)
        ax2.plot(epochs, val_aucs, label=label, linewidth=1.5)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('BCE Loss')
    ax1.set_title(f'{title} - Training Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('AUC-ROC')
    ax2.set_title(f'{title} - Validation AUC')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.5, 1.0)

    plt.tight_layout()
    return fig


def print_metrics_table(metrics_dict, experiment_name="Experiment"):
    """Print a formatted table of metrics.

    Args:
        metrics_dict: dict with metric names as keys
        experiment_name: name to display
    """
    print(f"\n{'='*50}")
    print(f"  {experiment_name} - Results")
    print(f"{'='*50}")
    for key, value in metrics_dict.items():
        print(f"  {key:<20s} {value:.4f}")
    print(f"{'='*50}\n")


def save_results(experiment_name, metrics_dict, filename=None):
    """Save experiment results to a JSON file for cross-notebook comparison.

    Args:
        experiment_name: e.g. '01_baseline_no_gnn'
        metrics_dict: dict of metric_name -> value
        filename: custom filename (default: experiment_name.json)
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if filename is None:
        filename = f"{experiment_name}.json"
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, 'w') as f:
        json.dump({'experiment': experiment_name, 'metrics': metrics_dict}, f, indent=2)
    print(f"Results saved to {path}")


def load_all_results():
    """Load all saved experiment results.

    Returns:
        dict mapping experiment_name -> metrics_dict
    """
    results = {}
    if not os.path.exists(RESULTS_DIR):
        return results
    for fname in sorted(os.listdir(RESULTS_DIR)):
        if fname.endswith('.json'):
            with open(os.path.join(RESULTS_DIR, fname)) as f:
                data = json.load(f)
                results[data['experiment']] = data['metrics']
    return results
