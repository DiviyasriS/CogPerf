"""Preprocessing modules for EEG and behavioral data."""

from cogperf.preprocessing.eeg import (
    EEGPreprocConfig,
    preprocess_raw,
    filter_and_reference,
    interpolate_bads,
    run_ica,
)

__all__ = [
    "EEGPreprocConfig",
    "preprocess_raw",
    "filter_and_reference",
    "interpolate_bads",
    "run_ica",
]
