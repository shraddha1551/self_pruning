"""
evaluate.py
-----------
Evaluation utilities: accuracy, confusion matrix, inference speed benchmark.
"""

import time
import logging
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return top-1 test accuracy (%)."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total


def confusion_matrix(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Compute 10x10 confusion matrix for CIFAR-10."""
    model.eval()
    matrix = np.zeros((10, 10), dtype=int)
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            for true, pred in zip(targets.numpy(), preds):
                matrix[true][pred] += 1
    return matrix


def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple = (64, 3, 32, 32),
    n_runs: int = 100,
) -> dict:
    """
    Benchmark forward-pass speed.

    Returns:
        dict with mean and std latency in milliseconds.
    """
    model.eval()
    dummy = torch.randn(*input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            model(dummy)

    timings = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(dummy)
            timings.append((time.perf_counter() - t0) * 1000)

    return {
        "mean_ms": float(np.mean(timings)),
        "std_ms": float(np.std(timings)),
        "batch_size": input_shape[0],
    }


def prune_model(model: nn.Module, threshold: float = 1e-2) -> int:
    """
    Hard-prune: zero out weights whose gate < threshold (in-place).
    This converts soft gating to actual sparse weights.

    Returns:
        Total number of weights zeroed out.
    """
    total_pruned = 0
    for module in model.modules():
        from model.prunable_layer import PrunableLinear
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).detach()
            mask = (gates >= threshold).float()
            with torch.no_grad():
                module.weight.mul_(mask)
            total_pruned += (mask == 0).sum().item()
    logger.info(f"Hard pruned {total_pruned} weights (threshold={threshold})")
    return total_pruned
