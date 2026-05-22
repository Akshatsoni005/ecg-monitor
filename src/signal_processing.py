"""ECG signal processing pipeline.

Implements filtering, R-peak detection (Pan-Tompkins),
heartbeat segmentation, and heart rate variability analysis.
All functions operate on 1D numpy arrays sampled at 360 Hz
(MIT-BIH standard).
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import zscore
from typing import Tuple, List, Dict, Optional


def bandpass_filter(ecg: np.ndarray, lowcut: float = 0.5, highcut: float = 45.0,
                    fs: int = 360, order: int = 4) -> np.ndarray:
    """Apply Butterworth bandpass filter to ECG signal.

    Removes baseline wander (<0.5 Hz) and high-frequency noise (>45 Hz)
    while preserving the QRS complex (5-30 Hz) and P/T waves.

    Args:
        ecg: Raw ECG signal, shape (N,).
        lowcut: Low cutoff frequency in Hz.
        highcut: High cutoff frequency in Hz.
        fs: Sampling frequency in Hz.
        order: Filter order.

    Returns:
        Filtered ECG signal.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = sp_signal.butter(order, [low, high], btype="band")
    return sp_signal.filtfilt(b, a, ecg).astype(np.float64)


def notch_filter(ecg: np.ndarray, freq: float = 50.0, fs: int = 360,
                 quality: float = 30.0) -> np.ndarray:
    """Apply notch filter to remove powerline interference.

    Removes 50 Hz (or 60 Hz) powerline noise using a second-order
    IIR notch filter.

    Args:
        ecg: ECG signal, shape (N,).
        freq: Notch frequency in Hz (50 for EU, 60 for US).
        fs: Sampling frequency in Hz.
        quality: Quality factor (higher = narrower notch).

    Returns:
        Filtered ECG signal.
    """
    w0 = freq / (fs / 2)
    b, a = sp_signal.iirnotch(w0, quality)
    return sp_signal.filtfilt(b, a, ecg).astype(np.float64)


def detect_r_peaks(ecg: np.ndarray, fs: int = 360) -> np.ndarray:
    """Detect R-peaks using the Pan-Tompkins algorithm.

    The algorithm applies:
    1. Bandpass filtering (5-15 Hz) to emphasize QRS complex
    2. Derivative to detect steep slopes
    3. Squaring to make all values positive
    4. Moving window integration for smoothing
    5. Adaptive thresholding for peak detection

    Args:
        ecg: Filtered ECG signal, shape (N,).
        fs: Sampling frequency in Hz.

    Returns:
        Array of R-peak sample indices.
    """
    # Step 1: Bandpass filter (5-15 Hz) for QRS enhancement
    nyq = 0.5 * fs
    b, a = sp_signal.butter(2, [5 / nyq, 15 / nyq], btype="band")
    filtered = sp_signal.filtfilt(b, a, ecg)

    # Step 2: Derivative filter (approximates d/dt)
    derivative = np.gradient(filtered)

    # Step 3: Squaring
    squared = derivative ** 2

    # Step 4: Moving window integration
    window_size = int(0.15 * fs)  # 150ms window
    integrated = np.convolve(squared, np.ones(window_size) / window_size, mode="same")

    # Step 5: Adaptive thresholding
    peaks = []
    threshold = np.mean(integrated) * 0.6
    min_distance = int(0.2 * fs)  # Minimum 200ms between beats (300 BPM max)

    i = 0
    while i < len(integrated):
        if integrated[i] > threshold:
            # Find local maximum within a small window
            search_start = max(0, i - 5)
            search_end = min(len(integrated), i + 10)
            local_max = search_start + np.argmax(integrated[search_start:search_end])

            # Verify this isn't too close to the last peak
            if not peaks or local_max - peaks[-1] >= min_distance:
                peaks.append(local_max)

            # Skip ahead past this beat
            i = local_max + min_distance

            # Adapt threshold based on signal level
            threshold = 0.4 * np.mean(integrated[max(0, local_max - 500):local_max + 1]) + 0.6 * threshold
        else:
            i += 1

    return np.array(peaks, dtype=np.int64)


def segment_heartbeats(ecg: np.ndarray, r_peaks: np.ndarray,
                       window_before: int = 90, window_after: int = 110) -> np.ndarray:
    """Extract fixed-length heartbeat segments around R-peaks.

    Each segment captures one complete PQRST complex:
    - window_before samples before R-peak (captures P wave and QRS onset)
    - window_after samples after R-peak (captures ST segment and T wave)
    - Default: 200 samples total (~556ms at 360 Hz)

    Args:
        ecg: ECG signal, shape (N,).
        r_peaks: Array of R-peak indices.
        window_before: Samples before R-peak.
        window_after: Samples after R-peak.

    Returns:
        Array of heartbeat segments, shape (num_beats, window_before + window_after).
    """
    seg_len = window_before + window_after
    segments = []

    for peak in r_peaks:
        start = peak - window_before
        end = peak + window_after
        if start >= 0 and end <= len(ecg):
            segments.append(ecg[start:end])

    return np.array(segments, dtype=np.float64)


def normalize_ecg(segment: np.ndarray) -> np.ndarray:
    """Normalize ECG segment using z-score normalization.

    Ensures zero mean and unit variance per beat,
    removing amplitude variation between leads and patients.

    Args:
        segment: ECG segment, shape (L,).

    Returns:
        Normalized segment.
    """
    std = np.std(segment)
    if std < 1e-8:
        return segment - np.mean(segment)
    return (segment - np.mean(segment)) / std


def compute_rr_intervals(r_peaks: np.ndarray, fs: int = 360) -> np.ndarray:
    """Compute RR intervals from R-peak positions.

    Args:
        r_peaks: Array of R-peak sample indices.
        fs: Sampling frequency in Hz.

    Returns:
        Array of RR intervals in seconds.
    """
    if len(r_peaks) < 2:
        return np.array([])
    return np.diff(r_peaks).astype(np.float64) / fs


def compute_hrv_features(rr_intervals: np.ndarray) -> Dict[str, float]:
    """Compute heart rate variability features.

    Standard HRV metrics used in clinical assessment:
    - SDNN: Standard deviation of NN intervals (overall variability)
    - RMSSD: Root mean square of successive differences (parasympathetic)
    - pNN50: Percentage of successive intervals differing >50ms

    Args:
        rr_intervals: RR intervals in seconds.

    Returns:
        Dict with SDNN, RMSSD, pNN50, mean_hr, mean_rr.
    """
    if len(rr_intervals) < 2:
        return {"sdnn": 0.0, "rmssd": 0.0, "pnn50": 0.0,
                "mean_hr": 0.0, "mean_rr": 0.0}

    rr_ms = rr_intervals * 1000  # Convert to milliseconds

    # SDNN
    sdnn = np.std(rr_ms)

    # RMSSD
    successive_diff = np.diff(rr_ms)
    rmssd = np.sqrt(np.mean(successive_diff ** 2))

    # pNN50
    pnn50 = np.sum(np.abs(successive_diff) > 50) / len(successive_diff) * 100

    # Mean heart rate
    mean_rr = np.mean(rr_intervals)
    mean_hr = 60.0 / mean_rr if mean_rr > 0 else 0

    return {
        "sdnn": float(sdnn),
        "rmssd": float(rmssd),
        "pnn50": float(pnn50),
        "mean_hr": float(mean_hr),
        "mean_rr": float(mean_rr),
    }


def preprocess_ecg(raw_ecg: np.ndarray, fs: int = 360) -> Tuple[np.ndarray, np.ndarray]:
    """Full preprocessing pipeline: filter → detect peaks → segment.

    Args:
        raw_ecg: Raw ECG signal, shape (N,).
        fs: Sampling frequency.

    Returns:
        Tuple of (segments, r_peaks).
    """
    # Filter
    filtered = bandpass_filter(raw_ecg, fs=fs)
    filtered = notch_filter(filtered, fs=fs)

    # Detect R-peaks
    r_peaks = detect_r_peaks(filtered, fs=fs)

    # Segment
    segments = segment_heartbeats(filtered, r_peaks)

    # Normalize each segment
    for i in range(len(segments)):
        segments[i] = normalize_ecg(segments[i])

    return segments, r_peaks
