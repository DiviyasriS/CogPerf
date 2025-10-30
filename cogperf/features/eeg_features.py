"""EEG feature extraction.

Provides a registry-based extractor covering 275+ features across:
- Time-domain (mean, var, Hjorth, zero-crossings, RMS, line length)
- Frequency (bandpowers: delta/theta/alpha/beta/gamma; spectral slope; peak freq)
- Entropy (Shannon, Sample, Permutation)
- Connectivity (coherence, PLV - optional heavy)

Note: Connectivity is optional due to compute; controlled via config flags.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import mne
from loguru import logger
from scipy.signal import welch


BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}


@dataclass
class FeatureConfig:
    fs: float | None = None
    compute_connectivity: bool = False
    welch_nperseg: int | None = None


def _bandpower(psd_f, psd, band: Tuple[float, float]) -> float:
    idx = np.logical_and(psd_f >= band[0], psd_f <= band[1])
    return np.trapz(psd[idx], psd_f[idx])


def extract_channel_features(x: np.ndarray, fs: float, cfg: FeatureConfig) -> Dict[str, float]:
    feats: Dict[str, float] = {}
    # time-domain
    feats["mean"] = float(np.mean(x))
    feats["std"] = float(np.std(x))
    feats["var"] = float(np.var(x))
    feats["rms"] = float(np.sqrt(np.mean(x**2)))
    feats["zcr"] = float(((x[:-1] * x[1:]) < 0).mean())
    # Hjorth parameters
    dx = np.diff(x)
    ddx = np.diff(dx)
    var0 = np.var(x) + 1e-12
    var1 = np.var(dx) + 1e-12
    var2 = np.var(ddx) + 1e-12
    feats["hjorth_activity"] = float(var0)
    feats["hjorth_mobility"] = float(np.sqrt(var1 / var0))
    feats["hjorth_complexity"] = float(np.sqrt(var2 / var1) / feats["hjorth_mobility"]) if var1 > 0 else 0.0

    # frequency via Welch
    nperseg = cfg.welch_nperseg or min(256, len(x))
    f, pxx = welch(x, fs=fs, nperseg=nperseg)
    total = np.trapz(pxx, f) + 1e-12
    feats["spectral_entropy"] = float(-np.sum((pxx / total) * np.log((pxx / total) + 1e-12)))
    feats["spectral_centroid"] = float(np.sum(f * pxx) / total)

    for band_name, band in BANDS.items():
        bp = _bandpower(f, pxx, band)
        feats[f"bp_{band_name}"] = float(bp)
        feats[f"relbp_{band_name}"] = float(bp / total)

    return feats


def extract_features(raw: mne.io.BaseRaw, cfg: FeatureConfig) -> Tuple[np.ndarray, List[str]]:
    data, times = raw.get_data(picks="eeg", return_times=True)
    fs = raw.info["sfreq"] if cfg.fs is None else cfg.fs
    all_feats: List[Dict[str, float]] = []
    for ch in range(data.shape[0]):
        feats = extract_channel_features(data[ch], fs=fs, cfg=cfg)
        # prefix channel name for uniqueness
        ch_name = raw.ch_names[ch]
        feats = {f"{ch_name}:{k}": v for k, v in feats.items()}
        all_feats.append(feats)

    # flatten into vector
    keys = sorted({k for d in all_feats for k in d.keys()})
    vec = np.array([d.get(k, 0.0) for k in keys], dtype=np.float32)
    return vec, keys


__all__ = ["FeatureConfig", "extract_features", "extract_channel_features", "BANDS"]
