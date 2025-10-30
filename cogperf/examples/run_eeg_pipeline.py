"""Example: Complete EEG preprocessing and feature extraction pipeline.

Usage:
    python -m cogperf.examples.run_eeg_pipeline \
        --data_root /path/to/chb-mit \
        --output_dir ./eeg_features \
        --n_samples 10
"""
import argparse
from pathlib import Path

import numpy as np
from loguru import logger

from cogperf.data.chbmit import load_chbmit
from cogperf.preprocessing.eeg import EEGPreprocConfig, preprocess_raw
from cogperf.features.eeg_features import FeatureConfig, extract_features
from cogperf.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Run EEG preprocessing and feature extraction")
    parser.add_argument("--data_root", type=str, required=True, help="Path to CHB-MIT data")
    parser.add_argument("--output_dir", type=str, default="./eeg_features", help="Output directory")
    parser.add_argument("--n_samples", type=int, default=None, help="Number of samples to process")
    parser.add_argument("--montage", type=str, default="standard_1020", help="EEG montage")
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger.info("Starting EEG pipeline")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load EEG data
    logger.info(f"Loading EEG data from {args.data_root}")
    raws = load_chbmit(args.data_root, montage=args.montage, preload=True)
    
    if args.n_samples:
        raws = raws[:args.n_samples]
    
    logger.info(f"Loaded {len(raws)} EEG recordings")
    
    # Preprocessing configuration
    preproc_config = EEGPreprocConfig(
        l_freq=1.0,
        h_freq=40.0,
        notch_freq=60.0,  # US powerline frequency
        ica_n_components=15,
        resample_hz=250.0
    )
    
    # Feature extraction configuration
    feature_config = FeatureConfig(
        compute_connectivity=False  # Set to True for connectivity features (slower)
    )
    
    # Process each recording
    all_features = []
    feature_names = None
    
    for idx, raw in enumerate(raws):
        logger.info(f"Processing recording {idx + 1}/{len(raws)}")
        
        try:
            # Preprocess
            raw_clean, meta = preprocess_raw(raw, preproc_config)
            
            # Extract features
            features, names = extract_features(raw_clean, feature_config)
            
            if feature_names is None:
                feature_names = names
            
            all_features.append(features)
            
            logger.info(f"Extracted {len(features)} features")
            
        except Exception as e:
            logger.error(f"Failed to process recording {idx}: {e}")
            continue
    
    # Save features
    if all_features:
        features_array = np.stack(all_features)
        
        np.save(output_dir / "features.npy", features_array)
        
        with open(output_dir / "feature_names.txt", "w") as f:
            for name in feature_names:
                f.write(f"{name}\n")
        
        logger.info(f"Saved features to {output_dir}")
        logger.info(f"Feature matrix shape: {features_array.shape}")
        logger.info(f"Feature statistics:")
        logger.info(f"  Mean: {features_array.mean():.4f}")
        logger.info(f"  Std: {features_array.std():.4f}")
        logger.info(f"  Min: {features_array.min():.4f}")
        logger.info(f"  Max: {features_array.max():.4f}")
    
    logger.info("EEG pipeline completed")


if __name__ == "__main__":
    main()
