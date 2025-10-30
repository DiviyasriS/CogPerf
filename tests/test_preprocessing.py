"""Tests for EEG preprocessing module."""
import pytest
import numpy as np
import mne

from cogperf.preprocessing.eeg import (
    EEGPreprocConfig,
    preprocess_raw,
    filter_and_reference,
    interpolate_bads,
    run_ica
)


@pytest.fixture
def synthetic_raw():
    """Create synthetic EEG data for testing."""
    sfreq = 250
    n_channels = 10
    n_samples = 1000
    
    # Create random data
    data = np.random.randn(n_channels, n_samples) * 1e-6
    
    # Create channel names
    ch_names = [f"EEG{i:03d}" for i in range(n_channels)]
    ch_types = ["eeg"] * n_channels
    
    # Create info
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    
    # Create Raw object
    raw = mne.io.RawArray(data, info)
    
    return raw


def test_filter_and_reference(synthetic_raw):
    """Test filtering and re-referencing."""
    config = EEGPreprocConfig(l_freq=1.0, h_freq=40.0, notch_freq=50.0)
    
    raw_filtered = filter_and_reference(synthetic_raw, config)
    
    assert raw_filtered is not None
    assert len(raw_filtered.ch_names) == len(synthetic_raw.ch_names)


def test_interpolate_bads(synthetic_raw):
    """Test bad channel interpolation."""
    # Mark a channel as bad
    synthetic_raw.info["bads"] = ["EEG001"]
    
    raw_interp = interpolate_bads(synthetic_raw)
    
    assert raw_interp is not None


def test_run_ica(synthetic_raw):
    """Test ICA artifact removal."""
    config = EEGPreprocConfig(ica_n_components=5)
    
    raw_clean, ica = run_ica(synthetic_raw, config)
    
    assert raw_clean is not None
    assert ica is not None
    assert ica.n_components_ == 5


def test_preprocess_raw(synthetic_raw):
    """Test full preprocessing pipeline."""
    config = EEGPreprocConfig(
        l_freq=1.0,
        h_freq=40.0,
        ica_n_components=5
    )
    
    raw_clean, meta = preprocess_raw(synthetic_raw, config)
    
    assert raw_clean is not None
    assert "ica" in meta
    assert len(raw_clean.ch_names) == len(synthetic_raw.ch_names)


def test_preprocessing_with_resampling(synthetic_raw):
    """Test preprocessing with resampling."""
    config = EEGPreprocConfig(
        l_freq=1.0,
        h_freq=40.0,
        resample_hz=125.0
    )
    
    raw_clean, _ = preprocess_raw(synthetic_raw, config)
    
    assert raw_clean.info["sfreq"] == 125.0
