"""
network.py
----------
Feed-forward network for CIFAR-10 classification using PrunableLinear layers.
CIFAR-10: 32x32 RGB images → 10 classes.
Input flattened to 3072 features.
"""

import torch
import torch.nn as nn
from model.prunable_layer import PrunableLinear


class SelfPruningNet(nn.Module):
    """
    A 4-layer feed-forward network where every linear layer is prunable.

    Architecture:
        Input (3072) → FC1 (1024) → BN → ReLU
                     → FC2 (512)  → BN → ReLU
                     → FC3 (256)  → BN → ReLU
                     → FC4 (10)   [logits]

    Batch Norm is applied after each hidden layer to stabilise training
    alongside the dynamic weight pruning.
    """

    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)

        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)

        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc4 = PrunableLinear(256, 10)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # Flatten: (B, 3, 32, 32) → (B, 3072)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)

        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)

        x = self.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)

        x = self.fc4(x)                     # Raw logits — loss fn applies softmax
        return x

    def get_prunable_layers(self) -> list[PrunableLinear]:
        """Return all PrunableLinear layers for gate analysis."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate norms across all prunable layers."""
        return sum(layer.sparsity_loss() for layer in self.get_prunable_layers())

    def compute_sparsity(self, threshold: float = 1e-2) -> dict:
        """
        Calculate percentage of weights effectively pruned (gate < threshold).

        Returns:
            dict with per-layer and overall sparsity stats.
        """
        total_weights = 0
        pruned_weights = 0
        stats = {}

        for name, module in self.named_modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                n_total = gates.numel()
                n_pruned = (gates < threshold).sum().item()
                stats[name] = {
                    "total": n_total,
                    "pruned": n_pruned,
                    "sparsity_pct": 100.0 * n_pruned / n_total,
                }
                total_weights += n_total
                pruned_weights += n_pruned

        stats["overall"] = {
            "total": total_weights,
            "pruned": pruned_weights,
            "sparsity_pct": 100.0 * pruned_weights / total_weights,
        }
        return stats

    def get_all_gates(self) -> torch.Tensor:
        """Concatenate all gate values into a single tensor for plotting."""
        gates = [layer.get_gates().flatten() for layer in self.get_prunable_layers()]
        return torch.cat(gates)
