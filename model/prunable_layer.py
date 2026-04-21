"""
prunable_layer.py
-----------------
A custom PyTorch linear layer augmented with learnable gate parameters.
Each weight has a corresponding gate_score that, after a Sigmoid activation,
controls whether that weight is active (gate ≈ 1) or pruned (gate ≈ 0).

Gradient flow is preserved through both `weight` and `gate_scores` because
all operations (sigmoid, element-wise multiply, F.linear) are differentiable
and part of PyTorch's autograd graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear with learnable pruning gates.

    For each weight w_ij, we maintain a gate_score g_ij (unconstrained scalar).
    During the forward pass:
        gate    = sigmoid(gate_score)          ∈ (0, 1)
        pruned_weight = weight * gate          element-wise
        output  = input @ pruned_weight.T + bias

    When a gate_score becomes very negative, sigmoid(gate_score) → 0,
    effectively removing that weight from the computation.

    Args:
        in_features  (int): Size of each input sample.
        out_features (int): Size of each output sample.
        bias         (bool): If True, adds a learnable bias. Default: True.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight parameter — shape: (out_features, in_features)
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # Gate scores — same shape as weight, initialised near 0.5 after sigmoid
        # Initialising to 0 means sigmoid(0) = 0.5 → gates start half-open
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self._init_weights()

    def _init_weights(self):
        """Kaiming uniform init for weight (same as nn.Linear default)."""
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Convert unconstrained scores → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise gate the weights (gradients flow through both)
        pruned_weights = self.weight * gates

        # Step 3: Standard affine transform with gated weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values for this layer (used in total loss)."""
        return torch.sigmoid(self.gate_scores).abs().sum()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )
