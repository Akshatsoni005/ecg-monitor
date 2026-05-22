"""Unit tests for ECG-Monitor."""

import numpy as np
import torch
import pytest
import sys
sys.path.insert(0, ".")

from src.signal_processing import (
    bandpass_filter, notch_filter, detect_r_peaks,
    segment_heartbeats, normalize_ecg,
    compute_rr_intervals, compute_hrv_features,
)
from src.features import extract_morphology_features, extract_frequency_features
from src.features import extract_statistical_features, extract_all_features
from src.model import ECGNet, ECGNetLite
from src.data_loader import (
    generate_normal_beat, generate_supraventricular_beat,
    generate_ventricular_beat, generate_fusion_beat,
    generate_synthetic_ecg, MITBIHDataset,
)
from src.quantization import quantize_model_int8, quantize_model_int4
from src.trainer import compute_class_weights, compute_confusion_matrix


class TestSignalProcessing:
    def test_bandpass_filter(self):
        signal = np.sin(2 * np.pi * 10 * np.arange(1000) / 360) + np.random.randn(1000) * 0.1
        filtered = bandpass_filter(signal)
        assert len(filtered) == len(signal)
        assert np.std(filtered) < np.std(signal)

    def test_notch_filter(self):
        t = np.arange(1000) / 360
        signal = np.sin(2 * np.pi * 10 * t) + 0.1 * np.sin(2 * np.pi * 50 * t)
        filtered = notch_filter(signal, freq=50.0)
        assert len(filtered) == len(signal)

    def test_detect_r_peaks(self):
        # Generate synthetic ECG with known peaks
        ecg = np.zeros(3600)  # 10 seconds at 360 Hz
        # Place peaks every ~360 samples (60 BPM)
        for i in range(0, 3600, 350):
            if i + 100 < 3600:
                ecg[i + 90] = 1.0  # R-peak
        filtered = bandpass_filter(ecg)
        peaks = detect_r_peaks(filtered)
        assert len(peaks) > 0

    def test_segment_heartbeats(self):
        signal = np.random.randn(1000)
        peaks = np.array([100, 300, 500, 700])
        segments = segment_heartbeats(signal, peaks)
        assert segments.shape[1] == 200

    def test_normalize_ecg(self):
        beat = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        normed = normalize_ecg(beat)
        assert abs(np.mean(normed)) < 1e-6
        assert abs(np.std(normed) - 1.0) < 1e-6

    def test_rr_intervals(self):
        peaks = np.array([100, 200, 300, 400])
        rr = compute_rr_intervals(peaks, fs=360)
        assert len(rr) == 3
        assert all(r > 0 for r in rr)

    def test_hrv_features(self):
        rr = np.array([0.8, 0.85, 0.82, 0.78, 0.9])
        hrv = compute_hrv_features(rr)
        assert "sdnn" in hrv
        assert "rmssd" in hrv
        assert hrv["mean_hr"] > 0


class TestFeatures:
    def test_morphology_features(self):
        beat = generate_normal_beat(200)
        features = extract_morphology_features(beat)
        assert "qrs_width_ms" in features
        assert features["qrs_width_ms"] > 0

    def test_frequency_features(self):
        beat = generate_normal_beat(200)
        features = extract_frequency_features(beat)
        assert "dominant_freq" in features
        assert "spectral_entropy" in features

    def test_statistical_features(self):
        beat = generate_normal_beat(200)
        features = extract_statistical_features(beat)
        assert "mean" in features
        assert "std" in features
        assert features["std"] > 0

    def test_all_features(self):
        beat = generate_normal_beat(200)
        features = extract_all_features(beat)
        assert features.dtype == np.float32
        assert len(features) > 0


class TestModels:
    def test_ecgnet_forward(self):
        model = ECGNet(num_classes=5)
        x = torch.randn(4, 1, 200)
        out = model(x)
        assert out.shape == (4, 5)

    def test_ecgnetlite_forward(self):
        model = ECGNetLite(num_classes=5)
        x = torch.randn(4, 1, 200)
        out = model(x)
        assert out.shape == (4, 5)

    def test_ecgnetlite_smaller(self):
        full = ECGNet(num_classes=5)
        lite = ECGNetLite(num_classes=5)
        full_params = sum(p.numel() for p in full.parameters())
        lite_params = sum(p.numel() for p in lite.parameters())
        assert lite_params < full_params


class TestDataLoader:
    def test_normal_beat(self):
        beat = generate_normal_beat(200)
        assert len(beat) == 200
        assert beat.max() > 0

    def test_ventricular_beat(self):
        beat = generate_ventricular_beat(200)
        assert len(beat) == 200

    def test_synthetic_dataset(self):
        beats, labels = generate_synthetic_ecg(num_samples=100)
        assert beats.shape == (100, 200)
        assert labels.shape == (100,)
        assert set(labels).issubset({0, 1, 2, 3, 4})

    def test_dataset_class(self):
        beats = np.random.randn(50, 200).astype(np.float32)
        labels = np.random.randint(0, 5, 50)
        dataset = MITBIHDataset(beats, labels)
        x, y = dataset[0]
        assert x.shape == (1, 200)
        assert y.shape == ()


class TestQuantization:
    def test_int8_quantize(self):
        model = ECGNetLite(num_classes=5)
        q_model = quantize_model_int8(model)
        x = torch.randn(1, 1, 200)
        with torch.no_grad():
            out = q_model(x)
        assert out.shape == (1, 5)

    def test_int4_quantize(self):
        model = ECGNetLite(num_classes=5)
        q_model = quantize_model_int4(model)
        x = torch.randn(1, 1, 200)
        with torch.no_grad():
            out = q_model(x)
        assert out.shape == (1, 5)


class TestTrainer:
    def test_class_weights(self):
        labels = np.array([0, 0, 0, 0, 0, 1, 2])
        weights = compute_class_weights(labels, num_classes=3)
        assert weights[0] < weights[1]  # Majority class gets lower weight

    def test_confusion_matrix(self):
        labels = np.array([0, 0, 1, 1, 2])
        preds = np.array([0, 0, 1, 0, 2])
        cm = compute_confusion_matrix(labels, preds, num_classes=3)
        assert cm.shape == (3, 3)
        assert cm[0, 0] == 2  # Two true negatives for class 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
