"""Clinical evaluation metrics for ECG arrhythmia detection.

Focuses on sensitivity (recall) and false negative rate,
which are critical for life-threatening arrhythmias.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)
from .features import AAMI_LABELS


def compute_sensitivity(labels: np.ndarray, preds: np.ndarray,
                        num_classes: int = 5) -> Dict[str, float]:
    """Compute sensitivity (recall) per class.

    Sensitivity = TP / (TP + FN)
    Critical for arrhythmia detection — missing a dangerous beat (FN)
    can be fatal.

    Args:
        labels: True labels.
        preds: Predicted labels.
        num_classes: Number of classes.

    Returns:
        Dict mapping class name to sensitivity.
    """
    sensitivities = {}
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        name = AAMI_LABELS.get(c, f"Class{c}")
        sensitivities[name] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return sensitivities


def compute_ppv(labels: np.ndarray, preds: np.ndarray,
                num_classes: int = 5) -> Dict[str, float]:
    """Compute Positive Predictive Value (precision) per class.

    PPV = TP / (TP + FP)

    Args:
        labels: True labels.
        preds: Predicted labels.
        num_classes: Number of classes.

    Returns:
        Dict mapping class name to PPV.
    """
    ppvs = {}
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        name = AAMI_LABELS.get(c, f"Class{c}")
        ppvs[name] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return ppvs


def compute_false_negative_rate(labels: np.ndarray, preds: np.ndarray,
                                target_class: int = 2) -> float:
    """Compute false negative rate for a specific class.

    FNR = FN / (TP + FN) = 1 - Sensitivity

    For ventricular beats (class V), missing them can be fatal.

    Args:
        labels: True labels.
        preds: Predicted labels.
        target_class: Class to compute FNR for (default 2 = Ventricular).

    Returns:
        False negative rate.
    """
    tp = ((preds == target_class) & (labels == target_class)).sum()
    fn = ((preds != target_class) & (labels == target_class)).sum()
    return float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0


def compute_f1_scores(labels: np.ndarray, preds: np.ndarray,
                      num_classes: int = 5) -> Dict[str, float]:
    """Compute F1 score per class.

    Args:
        labels: True labels.
        preds: Predicted labels.
        num_classes: Number of classes.

    Returns:
        Dict mapping class name to F1.
    """
    f1s = {}
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        name = AAMI_LABELS.get(c, f"Class{c}")
        f1s[name] = float(f1)
    return f1s


@torch.no_grad()
def get_predictions(model: nn.Module, dataloader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model on dataset and collect predictions.

    Args:
        model: Trained model.
        dataloader: Test DataLoader.
        device: torch device.

    Returns:
        Tuple of (labels, predictions, probabilities).
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        logits = model(batch_x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_labels.extend(batch_y.numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def generate_clinical_report(labels: np.ndarray, preds: np.ndarray) -> str:
    """Generate clinical evaluation report.

    Highlights critical metrics for arrhythmia detection
    including dangerous false negatives.

    Args:
        labels: True labels.
        preds: Predicted labels.

    Returns:
        Formatted clinical report string.
    """
    sensitivities = compute_sensitivity(labels, preds)
    ppvs = compute_ppv(labels, preds)
    f1s = compute_f1_scores(labels, preds)
    fnr_v = compute_false_negative_rate(labels, preds, target_class=2)

    cm = confusion_matrix(labels, preds)

    report = []
    report.append("=" * 60)
    report.append("  CLINICAL EVALUATION REPORT — ECG ARRHYTHMIA DETECTION")
    report.append("=" * 60)

    report.append("\n  Per-Class Metrics:")
    report.append(f"  {'Class':<5} {'Name':<20} {'Sensitivity':>12} {'PPV':>8} {'F1':>8}")
    report.append(f"  {'-'*53}")
    for c, name in AAMI_LABELS.items():
        report.append(
            f"  {c:<5} {name:<20} {sensitivities.get(name, 0):>12.3f} "
            f"{ppvs.get(name, 0):>8.3f} {f1s.get(name, 0):>8.3f}"
        )

    report.append(f"\n  CRITICAL METRIC — Ventricular False Negative Rate: {fnr_v:.4f}")
    if fnr_v > 0.1:
        report.append("  WARNING: FNR > 10% — model may miss dangerous arrhythmias!")
    elif fnr_v > 0.05:
        report.append("  CAUTION: FNR > 5% — consider adjusting class weights or threshold.")
    else:
        report.append("  OK: FNR within acceptable range.")

    report.append(f"\n  Overall Accuracy: {(preds == labels).mean():.4f}")
    report.append(f"  Total Samples: {len(labels)}")

    # Confusion matrix
    report.append("\n  Confusion Matrix:")
    report.append(f"  {'':>8} " + " ".join(f"{AAMI_LABELS.get(i, '?'):>6}" for i in range(5)))
    for i in range(5):
        row = " ".join(f"{cm[i, j]:>6}" for j in range(min(5, cm.shape[1])))
        report.append(f"  {AAMI_LABELS.get(i, '?'):>8} {row}")

    report.append("\n" + "=" * 60)
    return "\n".join(report)


def benchmark_latency(model: nn.Module, input_shape: Tuple = (1, 1, 200),
                      num_runs: int = 1000, device: str = "cpu") -> Dict[str, float]:
    """Benchmark per-beat inference latency.

    Args:
        model: Trained model.
        input_shape: Input tensor shape.
        num_runs: Number of inferences to average.
        device: Device to benchmark on.

    Returns:
        Dict with latency statistics.
    """
    import time
    model.eval().to(device)
    dummy = torch.randn(input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(50):
            model(dummy)

    if device == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "throughput_fps": float(1000 / np.mean(times)),
    }
