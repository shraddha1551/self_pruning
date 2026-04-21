"""
trainer.py
----------
Training loop with:
- Separate tracking of classification loss vs sparsity loss
- Epoch-level logging via Python's logging module
- Returns full history for plotting
"""

import logging
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.evaluate import evaluate

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    lambda_sparse: float,
    device: torch.device,
) -> dict:
    """
    Run one training epoch.

    Returns:
        dict with avg total_loss, cls_loss, sparse_loss for this epoch.
    """
    model.train()
    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    sparse_loss_sum = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        cls_loss = criterion(outputs, targets)
        sparse_loss = model.total_sparsity_loss()
        loss = cls_loss + lambda_sparse * sparse_loss

        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()

        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

    n = len(loader)
    return {
        "total_loss": total_loss_sum / n,
        "cls_loss": cls_loss_sum / n,
        "sparse_loss": sparse_loss_sum / n,
        "train_acc": 100.0 * correct / total,
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    lambda_sparse: float,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict:
    """
    Full training run for a given lambda value.

    Returns history dict with loss curves and final sparsity stats.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "total_loss": [], "cls_loss": [], "sparse_loss": [],
        "train_acc": [], "test_acc": [],
    }

    logger.info(f"Starting training | λ={lambda_sparse} | epochs={epochs} | lr={lr}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, lambda_sparse, device
        )
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        for k in ["total_loss", "cls_loss", "sparse_loss", "train_acc"]:
            history[k].append(train_metrics[k])
        history["test_acc"].append(test_acc)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:>3}/{epochs} | "
            f"Loss: {train_metrics['total_loss']:.4f} "
            f"(cls={train_metrics['cls_loss']:.4f}, "
            f"sparse={train_metrics['sparse_loss']:.4f}) | "
            f"Train Acc: {train_metrics['train_acc']:.2f}% | "
            f"Test Acc: {test_acc:.2f}% | "
            f"Time: {elapsed:.1f}s"
        )

    sparsity_stats = model.compute_sparsity()
    logger.info(
        f"Training complete | λ={lambda_sparse} | "
        f"Final Test Acc: {history['test_acc'][-1]:.2f}% | "
        f"Overall Sparsity: {sparsity_stats['overall']['sparsity_pct']:.2f}%"
    )

    history["sparsity_stats"] = sparsity_stats
    history["final_test_acc"] = history["test_acc"][-1]
    history["final_sparsity"] = sparsity_stats["overall"]["sparsity_pct"]
    history["all_gates"] = model.get_all_gates().numpy()

    return history
