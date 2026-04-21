"""
train.py
--------
Main entry point for the Self-Pruning Neural Network experiment.

Usage examples:
    # Run full experiment (all lambda values)
    python train.py

    # Run with a single lambda
    python train.py --lambdas 0.001

    # Custom epochs and learning rate
    python train.py --epochs 30 --lr 0.001 --lambdas 0.0001 0.001 0.01 0.05 0.1

    # Quick smoke test (fast, low accuracy)
    python train.py --epochs 3 --lambdas 0.001 0.01 --quick
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Local imports
from model.network import SelfPruningNet
from utils.trainer import train
from utils.evaluate import evaluate, confusion_matrix, benchmark_inference, prune_model
from utils.plots import (
    plot_gate_distribution,
    plot_sparsity_accuracy_tradeoff,
    plot_training_curves,
    plot_confusion_matrix,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/training.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def get_dataloaders(batch_size: int, quick: bool = False):
    """
    Download CIFAR-10 and return train/test DataLoaders.
    Applies standard normalisation for CIFAR-10 mean/std.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    # In quick mode, use a small subset for fast smoke testing
    if quick:
        from torch.utils.data import Subset
        train_dataset = Subset(train_dataset, range(2000))
        test_dataset  = Subset(test_dataset,  range(500))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size * 2, shuffle=False,
        num_workers=2, pin_memory=True
    )

    logger.info(
        f"Dataset loaded | Train: {len(train_dataset)} | Test: {len(test_dataset)}"
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10 Experiment"
    )
    parser.add_argument(
        "--lambdas", nargs="+", type=float,
        default=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05],
        help="List of sparsity regularisation strengths to evaluate",
    )
    parser.add_argument("--epochs",     type=int,   default=25,    help="Training epochs per lambda")
    parser.add_argument("--lr",         type=float, default=0.001, help="Adam learning rate")
    parser.add_argument("--batch-size", type=int,   default=128,   help="Batch size")
    parser.add_argument("--threshold",  type=float, default=1e-2,  help="Gate prune threshold")
    parser.add_argument("--quick",      action="store_true",        help="Quick mode (small subset)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    logger.info(f"Lambda values to test: {args.lambdas}")

    train_loader, test_loader = get_dataloaders(args.batch_size, quick=args.quick)

    all_results = []      # Collect summary per lambda for tradeoff plot
    best_history = None   # Track best lambda run for detailed plots
    best_lambda  = None

    # -----------------------------------------------------------------------
    # Run one experiment per lambda
    # -----------------------------------------------------------------------
    for lam in args.lambdas:
        logger.info(f"\n{'='*60}")
        logger.info(f"  Experiment: λ = {lam}")
        logger.info(f"{'='*60}")

        model = SelfPruningNet().to(device)

        history = train(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            lambda_sparse=lam,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )

        # Inference benchmark before hard pruning
        speed_before = benchmark_inference(model, device)
        logger.info(
            f"Inference (soft gates) | "
            f"Mean: {speed_before['mean_ms']:.2f}ms ± {speed_before['std_ms']:.2f}ms"
        )

        # Hard prune and re-benchmark
        prune_model(model, threshold=args.threshold)
        speed_after = benchmark_inference(model, device)
        logger.info(
            f"Inference (hard pruned) | "
            f"Mean: {speed_after['mean_ms']:.2f}ms ± {speed_after['std_ms']:.2f}ms"
        )

        test_acc_after_prune = evaluate(model, test_loader, device)
        logger.info(f"Test Acc after hard prune: {test_acc_after_prune:.2f}%")

        # Per-lambda plots
        plot_gate_distribution(history["all_gates"], lam)
        plot_training_curves(history, lam)

        result_entry = {
            "lambda":           lam,
            "test_accuracy":    history["final_test_acc"],
            "sparsity_pct":     history["final_sparsity"],
            "acc_after_prune":  test_acc_after_prune,
            "inference_before_ms": speed_before["mean_ms"],
            "inference_after_ms":  speed_after["mean_ms"],
        }
        all_results.append(result_entry)
        logger.info(f"Result: {result_entry}")

        # Keep the best accuracy run for confusion matrix
        if best_history is None or history["final_test_acc"] > (best_history["final_test_acc"] if best_history else 0):
            best_history = history
            best_lambda  = lam
            best_model   = model

    # -----------------------------------------------------------------------
    # Aggregate plots
    # -----------------------------------------------------------------------
    lambda_vals  = [r["lambda"]        for r in all_results]
    accuracies   = [r["test_accuracy"] for r in all_results]
    sparsities   = [r["sparsity_pct"]  for r in all_results]

    plot_sparsity_accuracy_tradeoff(lambda_vals, accuracies, sparsities)

    # Confusion matrix for best model
    cm = confusion_matrix(best_model, test_loader, device)
    plot_confusion_matrix(cm, CIFAR10_CLASSES, best_lambda)

    # -----------------------------------------------------------------------
    # Save results to JSON
    # -----------------------------------------------------------------------
    results_path = Path("results/experiment_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    # -----------------------------------------------------------------------
    # Print final summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 75)
    print(f"{'FINAL RESULTS SUMMARY':^75}")
    print("=" * 75)
    print(f"{'Lambda':>10} | {'Test Acc (%)':>12} | {'Sparsity (%)':>13} | {'After Prune (%)':>15}")
    print("-" * 75)
    for r in all_results:
        print(
            f"{r['lambda']:>10.4f} | "
            f"{r['test_accuracy']:>12.2f} | "
            f"{r['sparsity_pct']:>13.2f} | "
            f"{r['acc_after_prune']:>15.2f}"
        )
    print("=" * 75)


if __name__ == "__main__":
    main()
