"""Simulate real-time ECG monitoring.

Usage:
    python examples/realtime_sim.py --model runs/best.pt
"""

import argparse
import time
import torch
import numpy as np
import sys
sys.path.insert(0, ".")

from src.model import ECGNet, ECGNetLite
from src.data_loader import (
    generate_normal_beat, generate_supraventricular_beat,
    generate_ventricular_beat, generate_fusion_beat,
    generate_unknown_beat, add_noise,
)
from src.features import AAMI_LABELS

DANGER_LABELS = {"V": "VENTRICULAR ECTOPIC", "F": "FUSION BEAT"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-type", choices=["full", "lite"], default="lite")
    parser.add_argument("--num-beats", type=int, default=200)
    parser.add_argument("--danger-rate", type=float, default=0.1,
                        help="Fraction of beats that are dangerous arrhythmias")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    if args.model_type == "full":
        model = ECGNet(num_classes=5)
    else:
        model = ECGNetLite(num_classes=5)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()

    generators = [
        (generate_normal_beat, 0, "Normal"),
        (generate_supraventricular_beat, 1, "Supraventricular"),
        (generate_ventricular_beat, 2, "Ventricular"),
        (generate_fusion_beat, 3, "Fusion"),
        (generate_unknown_beat, 4, "Unknown"),
    ]

    print("=" * 60)
    print("  REAL-TIME ECG MONITORING SIMULATION")
    print("=" * 60)
    print(f"  Streaming {args.num_beats} beats...")
    print(f"  Danger rate: {args.danger_rate*100:.0f}%\n")

    stats = {"total": 0, "correct": 0, "alerts": 0, "missed_danger": 0}
    latencies = []

    for i in range(args.num_beats):
        # Decide if this is a dangerous beat
        is_danger = np.random.random() < args.danger_rate

        if is_danger:
            # Pick a dangerous type
            danger_idx = np.random.choice([2, 3])  # V or F
            gen, true_label, true_name = generators[danger_idx]
        else:
            # Normal or benign
            idx = np.random.choice([0, 1, 4], p=[0.8, 0.1, 0.1])
            gen, true_label, true_name = generators[idx]

        # Generate beat
        beat = gen(200)
        beat = add_noise(beat, snr_db=np.random.uniform(15, 30))

        # Classify
        x = torch.tensor(beat, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

        pred_label = logits.argmax(dim=1).item()
        confidence = probs[0, pred_label].item()
        pred_name = AAMI_LABELS[pred_label]

        stats["total"] += 1
        if pred_label == true_label:
            stats["correct"] += 1

        # Check for dangerous misclassifications
        if true_label in [2, 3] and pred_label != true_label:
            stats["missed_danger"] += 1
            alert = f"  ** MISSED DANGER: True={true_name}, Pred={pred_name} **"
            print(alert)
        elif pred_label in [2, 3]:
            stats["alerts"] += 1
            print(f"  ** ALERT: {AAMI_LABELS[pred_label]} detected (conf: {confidence:.2f}) **")

    # Summary
    print(f"\n{'='*60}")
    print(f"  MONITORING SUMMARY")
    print(f"{'='*60}")
    print(f"  Total beats:      {stats['total']}")
    print(f"  Accuracy:         {stats['correct']/stats['total']:.4f}")
    print(f"  Danger alerts:    {stats['alerts']}")
    print(f"  Missed dangers:   {stats['missed_danger']}")
    print(f"  Avg latency:      {np.mean(latencies):.2f} ms")
    print(f"  Max latency:      {np.max(latencies):.2f} ms")
    print(f"  Throughput:       {1000/np.mean(latencies):.0f} beats/sec")

    if stats["missed_danger"] > 0:
        fnr = stats["missed_danger"] / max(stats["alerts"] + stats["missed_danger"], 1)
        print(f"\n  WARNING: {stats['missed_danger']} dangerous beats missed!")
        print(f"  False negative rate for dangerous arrhythmias: {fnr:.2%}")


if __name__ == "__main__":
    main()
