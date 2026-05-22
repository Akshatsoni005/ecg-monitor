"""MIT-BIH dataset handling and synthetic ECG generation.

Generates realistic synthetic ECG signals for each AAMI
arrhythmia class with appropriate noise and morphology.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, Dict, List, Optional
from scipy import signal as sp_signal

from .features import AAMI_CLASSES, AAMI_LABELS


def generate_pqrst_wave(length: int = 200, r_amplitude: float = 1.0,
                        p_amplitude: float = 0.15, t_amplitude: float = 0.25,
                        q_depth: float = 0.1, s_depth: float = 0.2,
                        qrs_width: int = 12, pr_interval: int = 30,
                        st_segment: int = 20, t_width: int = 30) -> np.ndarray:
    """Generate a synthetic PQRST complex.

    Args:
        length: Total waveform length in samples.
        r_amplitude: R-wave peak amplitude.
        p_amplitude: P-wave amplitude.
        t_amplitude: T-wave amplitude.
        q_depth: Q-wave depth.
        s_depth: S-wave depth.
        qrs_width: QRS complex width in samples.
        pr_interval: PR interval in samples.
        st_segment: ST segment length in samples.
        t_width: T-wave width in samples.

    Returns:
        Synthetic ECG beat, shape (length,).
    """
    beat = np.zeros(length)
    center = length // 2

    # P wave (before QRS)
    p_start = center - pr_interval - 15
    p_end = center - pr_interval + 15
    if p_start >= 0 and p_end < length:
        p_wave = p_amplitude * np.sin(np.linspace(0, np.pi, p_end - p_start))
        beat[p_start:p_end] = p_wave

    # Q wave
    q_idx = center - qrs_width // 2
    if 0 <= q_idx < length:
        beat[q_idx] = -q_depth

    # R wave
    r_idx = center
    if 0 <= r_idx < length:
        beat[r_idx] = r_amplitude

    # S wave
    s_idx = center + qrs_width // 3
    if 0 <= s_idx < length:
        beat[s_idx] = -s_depth

    # QRS fill (connect Q-R-S)
    if q_idx >= 0 and r_idx < length:
        beat[q_idx:r_idx + 1] = np.linspace(beat[q_idx], beat[r_idx], r_idx - q_idx + 1)
    if r_idx >= 0 and s_idx < length:
        beat[r_idx:s_idx + 1] = np.linspace(beat[r_idx], beat[s_idx], s_idx - r_idx + 1)

    # ST segment
    st_start = s_idx + 1
    st_end = st_start + st_segment
    if st_start < length and st_end < length:
        beat[st_start:st_end] = 0.02  # Slight elevation

    # T wave
    t_start = st_end
    t_end = t_start + t_width
    if t_start < length and t_end < length:
        t_wave = t_amplitude * np.sin(np.linspace(0, np.pi, t_end - t_start))
        beat[t_start:t_end] = t_wave

    return beat


def generate_normal_beat(length: int = 200) -> np.ndarray:
    """Generate a normal sinus beat."""
    return generate_pqrst_wave(
        length, r_amplitude=np.random.uniform(0.8, 1.2),
        p_amplitude=np.random.uniform(0.1, 0.2),
        t_amplitude=np.random.uniform(0.2, 0.35),
    )


def generate_supraventricular_beat(length: int = 200) -> np.ndarray:
    """Generate a supraventricular ectopic beat.

    Features: narrow QRS, absent or abnormal P wave,
    slightly irregular morphology.
    """
    beat = generate_pqrst_wave(
        length,
        r_amplitude=np.random.uniform(0.6, 0.9),
        p_amplitude=np.random.uniform(0.0, 0.05),  # Absent/minimal P wave
        t_amplitude=np.random.uniform(0.15, 0.25),
        qrs_width=8,  # Narrow QRS
    )
    # Add slight morphology irregularity
    beat += np.random.randn(length) * 0.02
    return beat


def generate_ventricular_beat(length: int = 200) -> np.ndarray:
    """Generate a ventricular ectopic beat (PVC).

    Features: wide QRS, no P wave, bizarre morphology,
    typically inverted or biphasic.
    """
    beat = np.zeros(length)
    center = length // 2

    # Wide, bizarre QRS
    qrs_start = center - 20
    qrs_end = center + 20

    # Biphasic QRS
    if qrs_start >= 0 and qrs_end < length:
        half = (qrs_end - qrs_start) // 2
        beat[qrs_start:qrs_start + half] = -np.random.uniform(0.5, 1.0)
        beat[qrs_start + half:qrs_end] = np.random.uniform(0.3, 0.7)

    # Small or absent T wave (opposite to main QRS deflection)
    t_start = qrs_end + 10
    t_end = min(length, t_start + 20)
    if t_start < length:
        beat[t_start:t_end] = -np.random.uniform(0.05, 0.15)

    return beat


def generate_fusion_beat(length: int = 200) -> np.ndarray:
    """Generate a fusion beat (normal + ventricular)."""
    normal = generate_normal_beat(length)
    ventricular = generate_ventricular_beat(length)
    mix = np.random.uniform(0.3, 0.7)
    return mix * normal + (1 - mix) * ventricular


def generate_unknown_beat(length: int = 200) -> np.ndarray:
    """Generate an unclassifiable/paced beat."""
    # Noise-like with some structure
    beat = np.random.randn(length) * 0.3
    # Add a paced spike
    center = length // 2
    if 0 <= center < length:
        beat[center] = 1.5
    return beat


def add_noise(beat: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add realistic ECG noise.

    Components:
    - Baseline wander (0.05-0.5 Hz)
    - Muscle artifact (broadband)
    - Electrode motion artifact
    - Powerline interference (50 Hz)

    Args:
        beat: Clean ECG beat.
        snr_db: Signal-to-noise ratio in dB.

    Returns:
        Noisy ECG beat.
    """
    length = len(beat)
    signal_power = np.mean(beat ** 2)

    # Baseline wander
    t = np.arange(length)
    wander = 0.1 * np.sin(2 * np.pi * 0.1 * t / length)

    # Muscle artifact (high-freq noise)
    muscle = np.random.randn(length) * 0.05

    # Powerline interference
    powerline = 0.02 * np.sin(2 * np.pi * 50 * t / length)

    noise = wander + muscle + powerline

    # Scale noise to achieve target SNR
    noise_power = np.mean(noise ** 2)
    if noise_power > 0:
        scale = np.sqrt(signal_power / (10 ** (snr_db / 10) * noise_power))
        noise = noise * scale

    return beat + noise


BEAT_GENERATORS = {
    0: generate_normal_beat,
    1: generate_supraventricular_beat,
    2: generate_ventricular_beat,
    3: generate_fusion_beat,
    4: generate_unknown_beat,
}


def generate_synthetic_ecg(num_samples: int = 10000, classes: List[int] = None,
                           class_distribution: Optional[List[float]] = None,
                           snr_range: Tuple[float, float] = (15.0, 30.0),
                           length: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic ECG dataset with realistic class distribution.

    Default distribution mirrors MIT-BIH:
    - Normal: 70%
    - Supraventricular: 7%
    - Ventricular: 7%
    - Fusion: 3%
    - Unknown: 13%

    Args:
        num_samples: Total number of samples.
        classes: List of class indices to include.
        class_distribution: Per-class probability (must sum to 1).
        snr_range: (min, max) SNR in dB for noise injection.
        length: Beat segment length.

    Returns:
        Tuple of (beats, labels) arrays.
    """
    if classes is None:
        classes = [0, 1, 2, 3, 4]
    if class_distribution is None:
        class_distribution = [0.70, 0.07, 0.07, 0.03, 0.13]

    beats = []
    labels = []

    for _ in range(num_samples):
        # Sample class
        cls = np.random.choice(classes, p=class_distribution)
        gen = BEAT_GENERATORS[cls]
        beat = gen(length)

        # Add noise
        snr = np.random.uniform(*snr_range)
        beat = add_noise(beat, snr_db=snr)

        beats.append(beat)
        labels.append(cls)

    return np.array(beats, dtype=np.float32), np.array(labels, dtype=np.int64)


class MITBIHDataset(Dataset):
    """PyTorch dataset for ECG beat classification.

    Wraps pre-segmented ECG beats and their AAMI class labels.

    Args:
        beats: ECG beat segments, shape (N, L).
        labels: Class labels, shape (N,).
    """

    def __init__(self, beats: np.ndarray, labels: np.ndarray):
        self.beats = torch.tensor(beats, dtype=torch.float32).unsqueeze(1)  # (N, 1, L)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.beats[idx], self.labels[idx]


def create_dataloaders(beats: np.ndarray, labels: np.ndarray,
                       train_ratio: float = 0.7, val_ratio: float = 0.15,
                       batch_size: int = 64, seed: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split data and create train/val/test DataLoaders.

    Args:
        beats: ECG beat segments.
        labels: Class labels.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        batch_size: Batch size.
        seed: Random seed.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    dataset = MITBIHDataset(beats, labels)
    n = len(dataset)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
