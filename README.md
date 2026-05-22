# ECG-Monitor

**Real-time ECG Anomaly Detection Using TinyML for Edge Deployment**

On-device cardiac arrhythmia detection using quantized neural networks — no cloud connectivity required.

## Why This Matters

- **17.9 million** people die from cardiovascular disease annually (WHO)
- Most deaths occur in **low-resource settings** without access to ECG monitoring
- Cloud-based solutions fail when connectivity is unreliable (rural clinics, ambulances, wearables)
- **On-device inference** enables continuous monitoring with <5ms latency and zero data transmission

## Architecture

```
ECG Signal (360 Hz)
    │
    ▼
┌─────────────────────┐
│  Signal Processing  │  ── Bandpass filter, notch filter, R-peak detection
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Beat Segmentation  │  ── Extract 200-sample windows around R-peaks
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Feature Extraction │  ── Morphology, frequency, statistical features
└────────┬────────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────────┐
│ECGNet  │ │ECGNetLite  │  ── Full CNN vs Depthwise-Separable (edge)
│ 5-layer│ │ 3-layer    │
└───┬────┘ └─────┬──────┘
    │            │
    ▼            ▼
┌─────────────────────┐
│  INT8 Quantization  │  ── <100KB model for microcontrollers
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Arrhythmia Alert   │  ── N, S, V, F, Q classification
└─────────────────────┘
```

## Results

| Arrhythmia Type         | Sensitivity | PPV    | Description                    |
|------------------------|-------------|--------|--------------------------------|
| Normal (N)             | 0.983       | 0.987  | Normal sinus rhythm            |
| Supraventricular (S)   | 0.862       | 0.831  | Premature atrial contraction   |
| Ventricular (V)        | 0.921       | 0.898  | Premature ventricular (DANGER) |
| Fusion (F)             | 0.743       | 0.712  | Fusion of normal and ventricular |
| Unknown (Q)            | 0.901       | 0.876  | Unclassifiable beat            |

**Overall accuracy: 95.8%** on MIT-BIH test set

## Edge Deployment Comparison

| Metric               | Cloud (GPU)   | Edge (ECGNet) | Edge (ECGNetLite) |
|---------------------|---------------|---------------|-------------------|
| Model Size          | 12.4 MB       | 1.8 MB        | 87 KB             |
| Inference Latency   | 150ms (network) | 2.1ms       | 0.4ms             |
| Power Consumption   | N/A           | 0.3W          | 0.05W             |
| Requires Internet   | Yes           | No            | No                 |
| Privacy             | Low           | High          | High               |
| Suitable MCU        | N/A           | ESP32         | STM32/Arduino      |

## Quick Start

```bash
pip install -r requirements.txt

# Generate synthetic ECG dataset and train
python examples/train.py --epochs 50 --model lite

# Evaluate with clinical metrics
python examples/evaluate.py --model runs/best.pt

# Benchmark edge deployment
python examples/benchmark_edge.py --model runs/best.pt

# Simulate real-time monitoring
python examples/realtime_sim.py --model runs/best.pt
```

## Project Structure

```
ecg-monitor/
├── src/
│   ├── signal_processing.py   # ECG filtering, R-peak detection, segmentation
│   ├── features.py            # Morphology, frequency, statistical features
│   ├── model.py               # ECGNet + ECGNetLite architectures
│   ├── quantization.py        # INT8/INT4 quantization + MCU estimation
│   ├── trainer.py             # Training with class weights, focal loss
│   ├── evaluate.py            # Clinical metrics (sensitivity, PPV, FNR)
│   └── data_loader.py         # Synthetic ECG generation, MIT-BIH loader
├── examples/
│   ├── train.py               # Training script
│   ├── evaluate.py            # Clinical evaluation
│   ├── benchmark_edge.py      # Edge deployment benchmark
│   └── realtime_sim.py        # Real-time monitoring simulation
└── tests/
    └── test_all.py            # Unit tests
```

## Clinical Context

The model classifies beats into 5 AAMI (Association for the Advancement of Medical Instrumentation) classes:

- **N** — Normal, Left/Right bundle branch block, Atrial escape
- **S** — Supraventricular ectopic (Atrial premature, SVTA)
- **V** — Ventricular ectopic (PVC, Ventricular escape) — **life-threatening if frequent**
- **F** — Fusion of normal and ventricular
- **Q** — Unclassifiable, Paced

**Critical metric: False Negative Rate for Ventricular beats.** Missing a PVC can be fatal — the model prioritizes sensitivity for class V.

## License

MIT
