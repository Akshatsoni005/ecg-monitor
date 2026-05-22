"""ECG feature extraction for arrhythmia classification.

Extracts morphology, frequency, and statistical features
from heartbeat segments for use in ML classification.
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis, entropy as scipy_entropy
from typing import Dict, List


# MIT-BIH beat classification mapping (AAMI standard)
AAMI_CLASSES = {
    "N": 0,  # Normal
    "S": 1,  # Supraventricular
    "V": 2,  # Ventricular
    "F": 3,  # Fusion
    "Q": 4,  # Unknown
}

AAMI_LABELS = {v: k for k, v in AAMI_CLASSES.items()}

# MIT-BIH annotation to AAMI class mapping
MITBIH_TO_AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",  # Normal
    "A": "S", "a": "S", "J": "S", "S": "S",  # Supraventricular
    "V": "V", "E": "V",  # Ventricular
    "F": "F",  # Fusion
    "/": "Q", "f": "Q", "Q": "Q", "?": "Q",  # Unknown/Other
}


def extract_morphology_features(beat: np.ndarray, fs: int = 360) -> Dict[str, float]:
    """Extract morphological features from a single heartbeat.

    Detects QRS complex boundaries and measures P-wave, QRS,
    and T-wave characteristics critical for arrhythmia classification.

    Args:
        beat: ECG segment, shape (200,).
        fs: Sampling frequency.

    Returns:
        Dict of morphology features.
    """
    # R-peak is at index 90 (center of 200-sample window)
    r_idx = len(beat) // 2

    # QRS width: find QRS onset and offset
    qrs_half = int(0.06 * fs)  # 60ms search window
    q_region = beat[max(0, r_idx - qrs_half):r_idx]
    s_region = beat[r_idx:min(len(beat), r_idx + qrs_half)]

    # Q point (minimum before R)
    q_idx = r_idx - qrs_half + np.argmin(q_region) if len(q_region) > 0 else r_idx - 10
    # S point (minimum after R)
    s_idx = r_idx + np.argmin(s_region) if len(s_region) > 0 else r_idx + 10

    qrs_width = (s_idx - q_idx) / fs * 1000  # in ms
    qrs_amplitude = beat[r_idx] - min(beat[q_idx], beat[s_idx])

    # P-wave amplitude (30-70ms before QRS onset)
    p_start = max(0, q_idx - int(0.07 * fs))
    p_end = max(0, q_idx - int(0.03 * fs))
    p_region = beat[p_start:p_end]
    p_amplitude = np.max(p_region) - np.min(p_region) if len(p_region) > 0 else 0

    # T-wave amplitude (80-200ms after S point)
    t_start = min(len(beat), s_idx + int(0.08 * fs))
    t_end = min(len(beat), s_idx + int(0.2 * fs))
    t_region = beat[t_start:t_end]
    t_amplitude = np.max(t_region) - np.min(t_region) if len(t_region) > 0 else 0

    # ST-segment elevation (60-80ms after S point)
    st_start = min(len(beat), s_idx + int(0.02 * fs))
    st_end = min(len(beat), s_idx + int(0.08 * fs))
    st_level = np.mean(beat[st_start:st_end]) if st_end > st_start else 0

    # R-wave amplitude
    r_amplitude = beat[r_idx]

    # QRS area
    qrs_region = beat[max(0, q_idx):min(len(beat), s_idx + 1)]
    qrs_area = np.trapz(np.abs(qrs_region)) if len(qrs_region) > 1 else 0

    return {
        "qrs_width_ms": float(qrs_width),
        "qrs_amplitude": float(qrs_amplitude),
        "p_amplitude": float(p_amplitude),
        "t_amplitude": float(t_amplitude),
        "st_elevation": float(st_level),
        "r_amplitude": float(r_amplitude),
        "qrs_area": float(qrs_area),
    }


def extract_frequency_features(beat: np.ndarray, fs: int = 360) -> Dict[str, float]:
    """Extract frequency-domain features from a heartbeat.

    Uses FFT to analyze spectral content, which differs
    between normal and pathological beats.

    Args:
        beat: ECG segment, shape (200,).
        fs: Sampling frequency.

    Returns:
        Dict of frequency features.
    """
    # Compute FFT
    n = len(beat)
    fft_vals = np.fft.rfft(beat)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    power_spectrum = np.abs(fft_vals) ** 2

    # Normalize power spectrum
    total_power = np.sum(power_spectrum)
    if total_power < 1e-10:
        total_power = 1.0
    norm_power = power_spectrum / total_power

    # Dominant frequency
    dominant_freq = freqs[np.argmax(power_spectrum[1:]) + 1] if len(power_spectrum) > 1 else 0

    # Spectral entropy
    spectral_entropy = scipy_entropy(norm_power + 1e-10)

    # Band powers
    low_mask = (freqs >= 0.5) & (freqs < 5)
    mid_mask = (freqs >= 5) & (freqs < 15)
    high_mask = (freqs >= 15) & (freqs < 45)

    low_power = np.sum(power_spectrum[low_mask]) / total_power
    mid_power = np.sum(power_spectrum[mid_mask]) / total_power
    high_power = np.sum(power_spectrum[high_mask]) / total_power

    # Spectral edge frequency (95% of power)
    cumsum = np.cumsum(norm_power)
    se_idx = np.searchsorted(cumsum, 0.95)
    spectral_edge = freqs[min(se_idx, len(freqs) - 1)]

    # Band power ratio (diagnostic)
    mid_high_ratio = mid_power / (high_power + 1e-10)

    return {
        "dominant_freq": float(dominant_freq),
        "spectral_entropy": float(spectral_entropy),
        "low_band_power": float(low_power),
        "mid_band_power": float(mid_power),
        "high_band_power": float(high_power),
        "spectral_edge_freq": float(spectral_edge),
        "mid_high_ratio": float(mid_high_ratio),
    }


def extract_statistical_features(beat: np.ndarray) -> Dict[str, float]:
    """Extract statistical features from a heartbeat.

    Args:
        beat: ECG segment, shape (200,).

    Returns:
        Dict of statistical features.
    """
    return {
        "mean": float(np.mean(beat)),
        "std": float(np.std(beat)),
        "skewness": float(skew(beat)),
        "kurtosis": float(kurtosis(beat)),
        "zero_crossings": int(np.sum(np.diff(np.sign(beat)) != 0)),
        "max_value": float(np.max(beat)),
        "min_value": float(np.min(beat)),
        "range": float(np.max(beat) - np.min(beat)),
        "rms": float(np.sqrt(np.mean(beat ** 2))),
        "energy": float(np.sum(beat ** 2)),
    }


def extract_all_features(beat: np.ndarray, fs: int = 360) -> np.ndarray:
    """Extract combined feature vector from a heartbeat.

    Concatenates morphology, frequency, and statistical features
    into a single feature vector for ML classification.

    Args:
        beat: ECG segment, shape (200,).
        fs: Sampling frequency.

    Returns:
        Feature vector as numpy array.
    """
    morph = extract_morphology_features(beat, fs)
    freq = extract_frequency_features(beat, fs)
    stat = extract_statistical_features(beat)

    # Combine in deterministic order
    features = []
    features.extend(morph.values())
    features.extend(freq.values())
    features.extend(stat.values())

    return np.array(features, dtype=np.float32)


def get_feature_names() -> List[str]:
    """Get ordered list of feature names."""
    morph = extract_morphology_features(np.zeros(200))
    freq = extract_frequency_features(np.zeros(200))
    stat = extract_statistical_features(np.zeros(200))
    return list(morph.keys()) + list(freq.keys()) + list(stat.keys())
