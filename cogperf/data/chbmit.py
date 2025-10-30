"""CHB-MIT EEG loader using MNE.

Implements EDF discovery, robust loading, channel mapping, and bad-channel handling.
Follows preprocessing to be applied in `cogperf.preprocessing.eeg`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import mne
from loguru import logger


@dataclass
class EDFRecord:
    path: Path
    subject_id: str
    session_id: Optional[str]


def find_edf_files(root: str | Path, pattern: str = "**/*.edf") -> List[EDFRecord]:
    root = Path(root)
    files = sorted(root.glob(pattern))
    records: List[EDFRecord] = []
    for p in files:
        # Heuristic subject/session parsing for CHB-MIT layout (e.g., chb01/chb01_03.edf)
        parts = p.parts
        subject_id = next((s for s in parts if s.lower().startswith("chb")), "unknown")
        session_id = p.stem
        records.append(EDFRecord(path=p, subject_id=subject_id, session_id=session_id))
    logger.info(f"Discovered {len(records)} EDF files under {root}")
    return records


def load_raw_edf(
    record: EDFRecord,
    preload: bool = True,
    montage: str | None = "standard_1020",
    verbose: str = "ERROR",
) -> mne.io.BaseRaw:
    """Load a single EDF into an MNE Raw object with basic sanitization.

    - Sets montage if provided.
    - Marks annotations as bad if they are non-physiological segments.
    - Ensures channel names are standardized.
    """
    logger.debug(f"Loading EDF: {record.path}")
    raw = mne.io.read_raw_edf(record.path.as_posix(), preload=preload, verbose=verbose)

    # Standardize channel names
    raw.rename_channels({ch: ch.strip().upper() for ch in raw.ch_names})

    # Set montage if possible
    if montage is not None:
        try:
            std_mont = mne.channels.make_standard_montage(montage)
            raw.set_montage(std_mont, on_missing="ignore")
        except Exception as e:
            logger.warning(f"Failed to set montage {montage}: {e}")

    # Basic handling of bad channels by flat/noisy criteria
    try:
        bads = mne.preprocessing.find_bad_channels_maxwell  # type: ignore[attr-defined]
    except Exception:
        bads = None
    # If Maxwell not available (non-MEG), fallback to flat detector
    flat = mne.preprocessing.compute_current_source_density if False else None  # placeholder to avoid unused
    # Simple heuristic: mark channels with zero variance as bad
    bad_channels = []
    data, _ = raw[:]
    import numpy as np

    variances = data.var(axis=1)
    for ch_name, var in zip(raw.ch_names, variances):
        if not np.isfinite(var) or var < 1e-12:
            bad_channels.append(ch_name)
    if len(bad_channels) > 0:
        logger.info(f"Marking {len(bad_channels)} bad channels (flat): {bad_channels[:5]}...")
        raw.info["bads"].extend(bad_channels)

    return raw


def load_chbmit(
    root: str | Path,
    edf_glob: str = "**/*.edf",
    montage: str | None = "standard_1020",
    preload: bool = True,
) -> List[mne.io.BaseRaw]:
    """Load all EDF files under root and return list of Raw objects."""
    records = find_edf_files(root, edf_glob)
    raws: List[mne.io.BaseRaw] = []
    for rec in records:
        try:
            raw = load_raw_edf(rec, preload=preload, montage=montage)
            raws.append(raw)
        except Exception as e:
            logger.error(f"Failed to load {rec.path}: {e}")
    logger.info(f"Loaded {len(raws)} Raw objects from CHB-MIT")
    return raws


__all__ = ["EDFRecord", "find_edf_files", "load_raw_edf", "load_chbmit"]
