"""Clinical evaluation of ECG model.

Usage:
    python examples/evaluate.py --model runs/best.pt
"""

import argparse
import torch
import sys
sys.path.insert(0, ".")

from src.model import ECGNet, ECGNetLite
from src.data_loader import generate_synthetic_ecg, create_dataloaders
from src.evaluate import (
    get_predictions, generate_clinical_report,
    compute_false_negative_rate,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-type", choices=["full", "lite"], default="lite")
    parser.add_argument("--num-samples", type=int, default=5000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    if args.model_type == "full":
        model = ECGNet(num_classes=5)
    else:
        model = ECGNetLite(num_classes=5)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)

    # Generate test data
    beats, labels = generate_synthetic_ecg(num_samples=args.num_samples)
    _, _, test_loader = create_dataloaders(beats, labels)

    # Get predictions
    all_labels, all_preds, all_probs = get_predictions(model, test_loader, device)

    # Generate report
    report = generate_clinical_report(all_labels, all_preds)
    print(report)

    # Flag dangerous false negatives
    fnr_v = compute_false_negative_rate(all_labels, all_preds, target_class=2)
    if fnr_v > 0.1:
        print("\nDANGEROUS: More than 10% of ventricular beats are being missed!")
        print("Consider increasing class weight for class V or adjusting threshold.")


if __name__ == "__main__":
    main()
