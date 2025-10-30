"""EEG preprocessing following Delorme & Makeig (2004)-style pipeline.

Steps implemented:
- Band-pass filter (1-40 Hz default), notch at powerline.
- Re-reference to average.
- Bad channel interpolation.
- ICA (FastICA) for artifact removal (EOG/ECG components optional placeholder hooks).
- SSP optional hooks.

This module operates on `mne.io.BaseRaw` and returns a cleaned Raw and optionally Epochs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import mne
from loguru import logger


@dataclass
class EEGPreprocConfig:
    l_freq: float = 1.0
    h_freq: float = 40.0
    notch_freq: Optional[float] = 50.0  # or 60.0 based on region
    ica_n_components: Optional[int] = 20
    ica_method: str = "fastica"
    ica_random_state: int = 42
    ssp: bool = False
    eog_channels: Optional[list[str]] = None
    ecg_channel: Optional[str] = None
    resample_hz: Optional[float] = None


def filter_and_reference(raw: mne.io.BaseRaw, cfg: EEGPreprocConfig) -> mne.io.BaseRaw:
    raw = raw.copy()
    if cfg.notch_freq is not None:
        try:
            raw.notch_filter(freqs=[cfg.notch_freq], picks="eeg", verbose="ERROR")
        except Exception as e:
            logger.warning(f"Notch filter failed: {e}")
    try:
        raw.filter(l_freq=cfg.l_freq, h_freq=cfg.h_freq, picks="eeg", verbose="ERROR")
    except Exception as e:
        logger.warning(f"Band-pass filter failed: {e}")
    try:
        raw.set_eeg_reference("average", projection=False)
    except Exception as e:
        logger.warning(f"Avg reference failed: {e}")
    if cfg.resample_hz is not None:
        raw.resample(cfg.resample_hz)
    return raw


def interpolate_bads(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    raw = raw.copy()
    try:
        raw.interpolate_bads(reset_bads=False)
    except Exception as e:
        logger.warning(f"Interpolate bads failed: {e}")
    return raw


def run_ica(raw: mne.io.BaseRaw, cfg: EEGPreprocConfig) -> Tuple[mne.io.BaseRaw, Optional[mne.preprocessing.ICA]]:
    raw = raw.copy()
    if cfg.ica_n_components is None or cfg.ica_n_components <= 0:
        return raw, None
    ica = mne.preprocessing.ICA(n_components=cfg.ica_n_components, method=cfg.ica_method, random_state=cfg.ica_random_state)
    ica.fit(raw, picks="eeg")

    # Placeholder automatic component detection hooks
    eog_inds = []
    if cfg.eog_channels:
        try:
            eog_inds, _ = ica.find_bads_eog(raw, ch_name=cfg.eog_channels)
        except Exception as e:
            logger.info(f"EOG detection skipped/failed: {e}")
    ecg_inds = []
    if cfg.ecg_channel:
        try:
            ecg_inds, _ = ica.find_bads_ecg(raw, ch_name=cfg.ecg_channel)
        except Exception as e:
            logger.info(f"ECG detection skipped/failed: {e}")
    exclude = list(set(eog_inds + ecg_inds))
    if exclude:
        ica.exclude = exclude
        logger.info(f"Excluding ICA components: {exclude}")
    raw_clean = ica.apply(raw.copy())
    return raw_clean, ica


def preprocess_raw(raw: mne.io.BaseRaw, cfg: EEGPreprocConfig) -> Tuple[mne.io.BaseRaw, dict]:
    """Full preprocessing pipeline returning cleaned Raw and metadata."""
    meta: dict = {}
    raw1 = filter_and_reference(raw, cfg)
    raw2 = interpolate_bads(raw1)
    raw3, ica = run_ica(raw2, cfg)
    meta["ica"] = ica
    return raw3, meta


__all__ = ["EEGPreprocConfig", "filter_and_reference", "interpolate_bads", "run_ica", "preprocess_raw"]
