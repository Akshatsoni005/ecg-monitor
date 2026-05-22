"""Model quantization for microcontroller deployment.

Implements INT8/INT4 quantization with symmetric schemes,
ONNX/TFLite export, and MCU memory estimation.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple


def quantize_tensor(tensor: torch.Tensor, num_bits: int = 8,
                    scheme: str = "symmetric") -> Tuple[torch.Tensor, float, float]:
    """Quantize a float tensor to integer representation.

    Args:
        tensor: Float tensor to quantize.
        num_bits: Target bit width (4 or 8).
        scheme: 'symmetric' or 'asymmetric'.

    Returns:
        Tuple of (quantized_int_tensor, scale, zero_point).
    """
    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1

    if scheme == "symmetric":
        abs_max = tensor.abs().max().item()
        scale = abs_max / qmax if abs_max > 0 else 1.0
        zero_point = 0
    else:
        t_min = tensor.min().item()
        t_max = tensor.max().item()
        scale = (t_max - t_min) / (qmax - qmin) if t_max != t_min else 1.0
        zero_point = qmin - round(t_min / scale)

    q = torch.clamp(torch.round(tensor / scale + zero_point), qmin, qmax)
    return q.to(torch.int8 if num_bits <= 8 else torch.int16), scale, zero_point


def dequantize_tensor(q: torch.Tensor, scale: float, zero_point: float) -> torch.Tensor:
    """Dequantize integer tensor back to float."""
    return (q.float() - zero_point) * scale


class QuantizedConv1d(nn.Module):
    """INT8 quantized 1D convolution.

    Stores weights as INT8 with scale/zero-point metadata.
    """

    def __init__(self, conv: nn.Conv1d, num_bits: int = 8):
        super().__init__()
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.num_bits = num_bits

        q_w, self.w_scale, self.w_zp = quantize_tensor(conv.weight.data, num_bits=num_bits)
        self.register_buffer("q_weight", q_w)

        if conv.bias is not None:
            self.register_buffer("bias", conv.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = dequantize_tensor(self.q_weight, self.w_scale, self.w_zp)
        return F.conv1d(
            x, weight, self.bias,
            stride=self.stride, padding=self.padding,
            dilation=self.dilation, groups=self.groups,
        )


class QuantizedLinear(nn.Module):
    """INT8 quantized linear layer."""

    def __init__(self, linear: nn.Linear, num_bits: int = 8):
        super().__init__()
        self.num_bits = num_bits

        q_w, self.w_scale, self.w_zp = quantize_tensor(linear.weight.data, num_bits=num_bits)
        self.register_buffer("q_weight", q_w)

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = dequantize_tensor(self.q_weight, self.w_scale, self.w_zp)
        return F.linear(x, weight, self.bias)


import torch.nn.functional as F


def quantize_model_int8(model: nn.Module) -> nn.Module:
    """Quantize all Conv1d and Linear layers to INT8.

    Args:
        model: PyTorch model.

    Returns:
        Quantized model copy.
    """
    return _quantize_model(model, num_bits=8)


def quantize_model_int4(model: nn.Module) -> nn.Module:
    """Quantize all Conv1d and Linear layers to INT4.

    Args:
        model: PyTorch model.

    Returns:
        Quantized model copy.
    """
    return _quantize_model(model, num_bits=4)


def _quantize_model(model: nn.Module, num_bits: int = 8) -> nn.Module:
    """Internal quantization with specified bit width."""
    q_model = copy.deepcopy(model)

    for name, module in q_model.named_modules():
        if isinstance(module, nn.Conv1d):
            q_conv = QuantizedConv1d(module, num_bits=num_bits)
            _replace_module(q_model, name, q_conv)
        elif isinstance(module, nn.Linear):
            q_lin = QuantizedLinear(module, num_bits=num_bits)
            _replace_module(q_model, name, q_lin)

    return q_model


def _replace_module(root: nn.Module, name: str, new_module: nn.Module):
    """Replace a named submodule."""
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def estimate_mcu_memory(model: nn.Module) -> Dict[str, Dict[str, float]]:
    """Estimate memory requirements for different microcontrollers.

    Based on model parameters and activation memory at inference.

    Args:
        model: PyTorch model.

    Returns:
        Dict mapping MCU name to {flash_kb, ram_kb, fits, notes}.
    """
    # Calculate model memory
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_kb = param_bytes / 1024

    # Estimate activation memory (intermediate feature maps)
    # Conservative: assume 2x model size for activations at peak
    activation_kb = param_kb * 2

    total_ram_kb = param_kb + activation_kb

    mcus = {
        "STM32F4 (1MB Flash, 192KB RAM)": {
            "flash_kb": 1024,
            "ram_kb": 192,
        },
        "STM32L4 (512KB Flash, 128KB RAM)": {
            "flash_kb": 512,
            "ram_kb": 128,
        },
        "ESP32 (4MB Flash, 520KB RAM)": {
            "flash_kb": 4096,
            "ram_kb": 520,
        },
        "Arduino Nano 33 BLE (1MB Flash, 256KB RAM)": {
            "flash_kb": 1024,
            "ram_kb": 256,
        },
        "Arduino Nano 33 BLE Sense (1MB Flash, 256KB RAM)": {
            "flash_kb": 1024,
            "ram_kb": 256,
        },
    }

    results = {}
    for name, specs in mcus.items():
        flash_ok = param_kb <= specs["flash_kb"] * 0.8  # 80% utilization max
        ram_ok = total_ram_kb <= specs["ram_kb"] * 0.8
        fits = flash_ok and ram_ok

        notes = []
        if not flash_ok:
            notes.append(f"Model too large: {param_kb:.1f}KB > {specs['flash_kb']*0.8:.0f}KB flash")
        if not ram_ok:
            notes.append(f"RAM too large: {total_ram_kb:.1f}KB > {specs['ram_kb']*0.8:.0f}KB RAM")
        if fits:
            notes.append("Fits comfortably")

        results[name] = {
            "flash_kb": specs["flash_kb"],
            "ram_kb": specs["ram_kb"],
            "model_kb": round(param_kb, 2),
            "peak_ram_kb": round(total_ram_kb, 2),
            "fits": fits,
            "notes": "; ".join(notes),
        }

    return results


def export_onnx(model: nn.Module, input_shape: Tuple = (1, 1, 200),
                output_path: str = "model.onnx") -> str:
    """Export model to ONNX format.

    Args:
        model: PyTorch model.
        input_shape: Input tensor shape.
        output_path: Output file path.

    Returns:
        Path to exported file.
    """
    model.eval()
    dummy = torch.randn(input_shape)

    torch.onnx.export(
        model, dummy, output_path,
        input_names=["ecg_input"],
        output_names=["class_logits"],
        dynamic_axes={"ecg_input": {0: "batch"}, "class_logits": {0: "batch"}},
        opset_version=13,
        do_constant_folding=True,
    )
    return output_path


def export_tflite(model: nn.Module, input_shape: Tuple = (1, 1, 200),
                  output_path: str = "model.tflite", quantize: bool = True) -> str:
    """Export model to TFLite via ONNX.

    Args:
        model: PyTorch model.
        input_shape: Input tensor shape.
        output_path: Output file path.
        quantize: Apply INT8 quantization.

    Returns:
        Path to exported file or None if dependencies missing.
    """
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
    except ImportError:
        print("TFLite export requires onnx, onnx-tf, and tensorflow.")
        return None

    onnx_path = output_path.replace(".tflite", ".onnx")
    export_onnx(model, input_shape, onnx_path)

    onnx_model = onnx.load(onnx_path)
    tf_rep = prepare(onnx_model)
    tf_path = output_path.replace(".tflite", "_tf")
    tf_rep.export_graph(tf_path)

    converter = tf.lite.TFLiteConverter.from_saved_model(tf_path)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    import os, shutil
    os.remove(onnx_path)
    shutil.rmtree(tf_path, ignore_errors=True)

    return output_path
