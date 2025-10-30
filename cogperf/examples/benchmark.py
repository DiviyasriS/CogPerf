"""Benchmark script for performance testing.

Usage:
    python -m cogperf.examples.benchmark \
        --model_path ./trained_models/best_model.pt \
        --test_data ./test_features.npy \
        --output_dir ./benchmarks
"""
import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from cogperf.utils.logging import setup_logging


def benchmark_inference(
    model: nn.Module,
    test_data: torch.Tensor,
    num_runs: int = 1000,
    warmup_runs: int = 100,
    batch_sizes: List[int] = [1, 8, 32, 64]
) -> Dict[str, Dict[str, float]]:
    """Benchmark model inference performance.
    
    Args:
        model: PyTorch model
        test_data: Test data tensor
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs
        batch_sizes: List of batch sizes to test
    
    Returns:
        Dictionary of benchmark results
    """
    model.eval()
    device = next(model.parameters()).device
    results = {}
    
    for batch_size in batch_sizes:
        logger.info(f"Benchmarking batch_size={batch_size}")
        
        # Create batch
        if len(test_data) < batch_size:
            batch = test_data.repeat(batch_size // len(test_data) + 1, 1)[:batch_size]
        else:
            batch = test_data[:batch_size]
        
        batch = batch.to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(batch)
        
        # Synchronize if using GPU
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.perf_counter()
                _ = model(batch)
                
                if device.type == "cuda":
                    torch.cuda.synchronize()
                
                end = time.perf_counter()
                times.append((end - start) * 1000)  # Convert to ms
        
        # Compute statistics
        times = np.array(times)
        results[f"batch_{batch_size}"] = {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "throughput_samples_per_sec": batch_size / (np.mean(times) / 1000)
        }
        
        logger.info(f"  Mean: {results[f'batch_{batch_size}']['mean_ms']:.2f}ms")
        logger.info(f"  P95: {results[f'batch_{batch_size}']['p95_ms']:.2f}ms")
        logger.info(f"  P99: {results[f'batch_{batch_size}']['p99_ms']:.2f}ms")
        logger.info(f"  Throughput: {results[f'batch_{batch_size}']['throughput_samples_per_sec']:.1f} samples/sec")
    
    return results


def benchmark_memory(model: nn.Module, test_data: torch.Tensor) -> Dict[str, float]:
    """Benchmark model memory usage.
    
    Args:
        model: PyTorch model
        test_data: Test data tensor
    
    Returns:
        Dictionary of memory statistics
    """
    device = next(model.parameters()).device
    
    if device.type != "cuda":
        logger.warning("Memory benchmarking only available for CUDA devices")
        return {}
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Measure model parameters memory
    param_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    
    # Measure inference memory
    batch = test_data[:32].to(device)
    
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(batch)
    
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    return {
        "param_memory_mb": param_memory,
        "peak_inference_memory_mb": peak_memory,
        "total_memory_mb": param_memory + peak_memory
    }


def benchmark_onnx(
    onnx_path: str,
    test_data: np.ndarray,
    num_runs: int = 1000
) -> Dict[str, float]:
    """Benchmark ONNX model inference.
    
    Args:
        onnx_path: Path to ONNX model
        test_data: Test data array
        num_runs: Number of benchmark runs
    
    Returns:
        Dictionary of benchmark results
    """
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning("ONNX Runtime not available")
        return {}
    
    logger.info(f"Benchmarking ONNX model: {onnx_path}")
    
    # Load model
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    session = ort.InferenceSession(onnx_path, sess_options=sess_options)
    input_name = session.get_inputs()[0].name
    
    # Prepare data
    batch = test_data[:1].astype(np.float32)
    
    # Warmup
    for _ in range(100):
        _ = session.run(None, {input_name: batch})
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = session.run(None, {input_name: batch})
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    times = np.array(times)
    
    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "throughput_samples_per_sec": 1000 / np.mean(times)
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark model performance")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test_data", type=str, required=True, help="Path to test data")
    parser.add_argument("--onnx_path", type=str, default=None, help="Path to ONNX model (optional)")
    parser.add_argument("--output_dir", type=str, default="./benchmarks", help="Output directory")
    parser.add_argument("--num_runs", type=int, default=1000, help="Number of benchmark runs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    setup_logging()
    logger.info("Starting benchmark")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    logger.info(f"Loading test data from {args.test_data}")
    test_data_np = np.load(args.test_data)
    test_data = torch.tensor(test_data_np, dtype=torch.float32)
    
    logger.info(f"Test data shape: {test_data.shape}")
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # Assuming model is saved in checkpoint
    # You may need to adjust this based on your model structure
    from cogperf.models.neural_ode import NeuralODE, NeuralODEConfig
    
    config = NeuralODEConfig()
    model = NeuralODE(config, input_dim=test_data.shape[1], output_dim=1)
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(args.device)
    model.eval()
    
    logger.info(f"Model loaded on {args.device}")
    
    # Benchmark inference
    logger.info("Benchmarking inference performance")
    inference_results = benchmark_inference(
        model, test_data, num_runs=args.num_runs
    )
    
    # Benchmark memory
    logger.info("Benchmarking memory usage")
    memory_results = benchmark_memory(model, test_data)
    
    # Benchmark ONNX if provided
    onnx_results = {}
    if args.onnx_path:
        logger.info("Benchmarking ONNX model")
        onnx_results = benchmark_onnx(args.onnx_path, test_data_np, num_runs=args.num_runs)
    
    # Combine results
    all_results = {
        "pytorch_inference": inference_results,
        "memory": memory_results,
        "onnx_inference": onnx_results
    }
    
    # Save results
    import json
    results_path = output_dir / "benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"Benchmark results saved to {results_path}")
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("="*60)
    
    if inference_results:
        logger.info("\nPyTorch Inference (batch_size=1):")
        batch_1 = inference_results.get("batch_1", {})
        logger.info(f"  Mean: {batch_1.get('mean_ms', 0):.2f}ms")
        logger.info(f"  P95: {batch_1.get('p95_ms', 0):.2f}ms")
        logger.info(f"  P99: {batch_1.get('p99_ms', 0):.2f}ms")
    
    if memory_results:
        logger.info("\nMemory Usage:")
        logger.info(f"  Parameters: {memory_results.get('param_memory_mb', 0):.2f} MB")
        logger.info(f"  Peak Inference: {memory_results.get('peak_inference_memory_mb', 0):.2f} MB")
    
    if onnx_results:
        logger.info("\nONNX Inference:")
        logger.info(f"  Mean: {onnx_results.get('mean_ms', 0):.2f}ms")
        logger.info(f"  P95: {onnx_results.get('p95_ms', 0):.2f}ms")
        logger.info(f"  P99: {onnx_results.get('p99_ms', 0):.2f}ms")
        
        if inference_results and "batch_1" in inference_results:
            speedup = inference_results["batch_1"]["mean_ms"] / onnx_results["mean_ms"]
            logger.info(f"  Speedup vs PyTorch: {speedup:.2f}x")
    
    logger.info("="*60)


if __name__ == "__main__":
    main()
