"""Shared training utilities for all experiment notebooks."""

import torch
import torch.nn.functional as F
from utils.metrics import evaluate_link_prediction


class TrainingHistory:
    """Stores loss and metrics per epoch for easy plotting and comparison."""

    def __init__(self):
        self.train_losses = []
        self.val_aucs = []
        self.val_aps = []

    def record(self, loss, val_auc=None, val_ap=None):
        self.train_losses.append(loss)
        if val_auc is not None:
            self.val_aucs.append(val_auc)
        if val_ap is not None:
            self.val_aps.append(val_ap)

    def best_val_auc(self):
        return max(self.val_aucs) if self.val_aucs else 0.0

    def to_dict(self):
        return {
            'train_loss': self.train_losses,
            'val_auc': self.val_aucs,
            'val_ap': self.val_aps,
        }


def train_epoch(model, optimizer, train_data):
    """Run a single training epoch for link prediction.

    Expects the model's forward() to return raw logits for edges in
    train_data['user', 'rates', 'movie'].edge_label_index.

    Returns:
        float: training loss
    """
    model.train()
    optimizer.zero_grad()

    pred = model(train_data)
    target = train_data['user', 'rates', 'movie'].edge_label.float()

    loss = F.binary_cross_entropy_with_logits(pred, target)
    loss.backward()
    optimizer.step()

    return float(loss)


@torch.no_grad()
def evaluate_model(model, data):
    """Evaluate a model on validation/test data.

    Returns:
        dict with 'auc' and 'ap'
    """
    model.eval()
    pred = model(data)
    target = data['user', 'rates', 'movie'].edge_label.float()
    return evaluate_link_prediction(pred, target)


def train_loop(model, optimizer, train_data, val_data, num_epochs=100,
               print_every=10, verbose=True):
    """Full training loop with validation.

    Returns:
        TrainingHistory
    """
    history = TrainingHistory()

    if verbose:
        print(f"{'Epoch':>6} {'Loss':>10} {'Val AUC':>10} {'Val AP':>10}")
        print("-" * 40)

    for epoch in range(1, num_epochs + 1):
        loss = train_epoch(model, optimizer, train_data)
        val_metrics = evaluate_model(model, val_data)

        history.record(loss, val_metrics['auc'], val_metrics['ap'])

        if verbose and (epoch % print_every == 0 or epoch == 1):
            print(f"{epoch:>6d} {loss:>10.4f} {val_metrics['auc']:>10.4f} {val_metrics['ap']:>10.4f}")

    if verbose:
        print("-" * 40)
        print(f"Best val AUC: {history.best_val_auc():.4f}")

    return history
