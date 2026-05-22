"""Benchmark edge deployment feasibility.

Usage:
    python examples/benchmark_edge.py --model runs/best.pt
"""

import argparse
import torch
import sys
sys.path.insert(0, ".")

from src.model import ECGNet, ECGNetLite, count_parameters, model_size_mb
from src.data_loader import generate_synthetic_ecg, create_dataloaders
from src.quantization import quantize_model_int8, quantize_model_int4, estimate_mcu_memory
from src.evaluate import validate, benchmark_latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-type", choices=["full", "lite"], default="lite")
    parser.add_argument("--num-samples", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    if args.model_type == "full":
        base_model = ECGNet(num_classes=5)
    else:
        base_model = ECGNetLite(num_classes=5)
    base_model.load_state_dict(torch.load(args.model, map_location=device))
    base_model = base_model.to(device)

    # Test data
    beats, labels = generate_synthetic_ecg(num_samples=args.num_samples)
    _, _, test_loader = create_dataloaders(beats, labels, batch_size=64)

    print("=" * 70)
    print("  EDGE DEPLOYMENT BENCHMARK")
    print("=" * 70)

    # 1. Original model
    print("\n--- Original (FP32) ---")
    orig_metrics = validate(base_model, test_loader, device)
    orig_latency = benchmark_latency(base_model)
    print(f"  Accuracy:   {orig_metrics['accuracy']:.4f}")
    print(f"  Params:     {count_parameters(base_model):,}")
    print(f"  Size:       {model_size_mb(base_model):.3f} MB")
    print(f"  Latency:    {orig_latency['mean_ms']:.2f} ms")

    # 2. INT8 quantized
    print("\n--- INT8 Quantized ---")
    q8_model = quantize_model_int8(base_model.cpu())
    q8_metrics = validate(q8_model, test_loader, "cpu")
    q8_latency = benchmark_latency(q8_model, device="cpu")
    print(f"  Accuracy:   {q8_metrics['accuracy']:.4f}")
    print(f"  Size:       {model_size_mb(q8_model):.3f} MB")
    print(f"  Latency:    {q8_latency['mean_ms']:.2f} ms")
    print(f"  Acc drop:   {orig_metrics['accuracy'] - q8_metrics['accuracy']:.4f}")

    # 3. INT4 quantized
    print("\n--- INT4 Quantized ---")
    q4_model = quantize_model_int4(base_model.cpu())
    q4_metrics = validate(q4_model, test_loader, "cpu")
    q4_latency = benchmark_latency(q4_model, device="cpu")
    print(f"  Accuracy:   {q4_metrics['accuracy']:.4f}")
    print(f"  Size:       {model_size_mb(q4_model):.3f} MB")
    print(f"  Latency:    {q4_latency['mean_ms']:.2f} ms")
    print(f"  Acc drop:   {orig_metrics['accuracy'] - q4_metrics['accuracy']:.4f}")

    # 4. MCU feasibility
    print("\n--- MCU Feasibility ---")
    mcu_report = estimate_mcu_memory(q8_model)
    for mcu, info in mcu_report.items():
        status = "FITS" if info["fits"] else "NO FIT"
        print(f"\n  {mcu}: {status}")
        print(f"    Model: {info['model_kb']:.1f} KB | Peak RAM: {info['peak_ram_kb']:.1f} KB")
        print(f"    {info['notes']}")

    # Summary
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  {'Config':<15} {'Accuracy':>10} {'Size':>10} {'Latency':>12}")
    print(f"  {'-'*47}")
    print(f"  {'FP32':<15} {orig_metrics['accuracy']:>10.4f} {model_size_mb(base_model):>8.3f}MB {orig_latency['mean_ms']:>10.2f}ms")
    print(f"  {'INT8':<15} {q8_metrics['accuracy']:>10.4f} {model_size_mb(q8_model):>8.3f}MB {q8_latency['mean_ms']:>10.2f}ms")
    print(f"  {'INT4':<15} {q4_metrics['accuracy']:>10.4f} {model_size_mb(q4_model):>8.3f}MB {q4_latency['mean_ms']:>10.2f}ms")


if __name__ == "__main__":
    main()
