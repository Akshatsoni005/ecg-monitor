"""Training pipeline for ECG classification models.

Supports class-weighted cross-entropy, focal loss,
per-class metrics, and mixup data augmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class FocalLoss(nn.Module):
    """Focal loss for imbalanced classification.

    Down-weights easy examples and focuses on hard negatives.
    Particularly useful for ECG where 90%+ beats are normal.

    Args:
        alpha: Per-class weights.
        gamma: Focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def compute_class_weights(labels: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced data.

    Args:
        labels: Array of class labels.
        num_classes: Total number of classes.

    Returns:
        Tensor of per-class weights.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = total / (num_classes * counts + 1e-6)
    # Normalize so mean weight is 1.0
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def mixup_data(x: torch.Tensor, y: torch.Tensor,
               alpha: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply mixup data augmentation.

    Mixes pairs of samples with random interpolation weight.

    Args:
        x: Input tensors, shape (B, C, L).
        y: Labels, shape (B,).
        alpha: Beta distribution parameter.

    Returns:
        Tuple of (mixed_x, y_a, y_b, lam).
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def train_epoch(model: nn.Module, dataloader, optimizer, device,
                class_weights: Optional[torch.Tensor] = None,
                use_focal: bool = False, use_mixup: bool = True,
                mixup_alpha: float = 0.2) -> Dict[str, float]:
    """Train for one epoch.

    Args:
        model: ECG classification model.
        dataloader: Training DataLoader.
        optimizer: Optimizer.
        device: torch device.
        class_weights: Per-class loss weights.
        use_focal: Use focal loss instead of cross-entropy.
        use_mixup: Apply mixup augmentation.
        mixup_alpha: Mixup interpolation strength.

    Returns:
        Dict with loss, accuracy.
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    if use_focal:
        criterion = FocalLoss(alpha=class_weights.to(device) if class_weights is not None else None)
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None
        )

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        if use_mixup and np.random.random() < 0.5:
            mixed_x, y_a, y_b, lam = mixup_data(batch_x, batch_y, mixup_alpha)
            logits = model(mixed_x)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
        else:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == batch_y).sum().item()
        total += batch_x.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


@torch.no_grad()
def validate(model: nn.Module, dataloader, device,
             class_weights: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """Validate model and compute per-class metrics.

    Args:
        model: ECG classification model.
        dataloader: Validation DataLoader.
        device: torch device.
        class_weights: Per-class loss weights.

    Returns:
        Dict with loss, accuracy, per-class accuracy.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )

    total_loss = 0
    all_preds = []
    all_labels = []
    total = 0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        total_loss += loss.item() * batch_x.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())
        total += batch_x.size(0)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Per-class accuracy
    num_classes = int(max(all_labels.max(), all_preds.max())) + 1
    per_class_acc = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_acc[f"class_{c}_acc"] = float((all_preds[mask] == c).mean())

    # Per-class precision, recall, F1
    per_class_metrics = {}
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum()
        fp = ((all_preds == c) & (all_labels != c)).sum()
        fn = ((all_preds != c) & (all_labels == c)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        per_class_metrics[f"class_{c}_precision"] = float(precision)
        per_class_metrics[f"class_{c}_recall"] = float(recall)
        per_class_metrics[f"class_{c}_f1"] = float(f1)

    results = {
        "loss": total_loss / total,
        "accuracy": float((all_preds == all_labels).mean()),
    }
    results.update(per_class_acc)
    results.update(per_class_metrics)

    return results


class EarlyStopping:
    """Early stopping with patience.

    Args:
        patience: Epochs to wait for improvement.
        min_delta: Minimum change to qualify as improvement.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, val_loss: int, epoch: int) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def compute_confusion_matrix(labels: np.ndarray, preds: np.ndarray,
                             num_classes: int = 5) -> np.ndarray:
    """Compute confusion matrix.

    Args:
        labels: True labels.
        preds: Predicted labels.
        num_classes: Number of classes.

    Returns:
        Confusion matrix, shape (num_classes, num_classes).
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def save_checkpoint(model: nn.Module, optimizer, epoch: int,
                    val_loss: float, path: str):
    """Save training checkpoint."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }, path)


def load_checkpoint(model: nn.Module, optimizer, path: str,
                    device) -> Tuple[int, float]:
    """Load training checkpoint.

    Returns:
        Tuple of (epoch, val_loss).
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["epoch"], ckpt["val_loss"]
