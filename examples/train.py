"""Train ECG classification model.

Usage:
    python examples/train.py --epochs 50 --model lite --lr 0.001
"""

import argparse
import torch
import sys
sys.path.insert(0, ".")

from src.model import ECGNet, ECGNetLite, count_parameters, model_size_mb
from src.data_loader import generate_synthetic_ecg, create_dataloaders
from src.trainer import (
    train_epoch, validate, EarlyStopping,
    compute_class_weights, save_checkpoint,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--model", choices=["full", "lite"], default="lite")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--use-focal", action="store_true")
    parser.add_argument("--output", type=str, default="runs/best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Generate dataset
    print("Generating synthetic ECG dataset...")
    beats, labels = generate_synthetic_ecg(num_samples=args.num_samples)
    train_loader, val_loader, test_loader = create_dataloaders(
        beats, labels, batch_size=args.batch_size
    )

    # Class weights
    class_weights = compute_class_weights(labels)
    print(f"Class weights: {class_weights.numpy()}")

    # Model
    if args.model == "full":
        model = ECGNet(num_classes=5)
    else:
        model = ECGNetLite(num_classes=5)
    model = model.to(device)

    print(f"Model: {args.model}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Size: {model_size_mb(model):.3f} MB")

    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    early_stop = EarlyStopping(patience=10)

    best_val_acc = 0
    for epoch in range(args.epochs):
        train_metrics = train_epoch(
            model, train_loader, optimizer, device,
            class_weights=class_weights,
            use_focal=args.use_focal,
        )
        val_metrics = validate(model, val_loader, device, class_weights=class_weights)

        scheduler.step(val_metrics["loss"])

        print(f"Epoch {epoch+1}/{args.epochs} "
              f"| Train loss: {train_metrics['loss']:.4f} acc: {train_metrics['accuracy']:.4f} "
              f"| Val loss: {val_metrics['loss']:.4f} acc: {val_metrics['accuracy']:.4f}")

        # Save best
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            import os
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"  Saved best model (acc: {best_val_acc:.4f})")

        if early_stop(val_metrics["loss"], epoch):
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Final test
    model.load_state_dict(torch.load(args.output, map_location=device))
    test_metrics = validate(model, test_loader, device)
    print(f"\nTest accuracy: {test_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
