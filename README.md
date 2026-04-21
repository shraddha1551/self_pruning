# Self-Pruning Neural Network

A feed-forward neural network that **learns to prune itself during training** using learnable sigmoid gates and L1 sparsity regularisation — applied to CIFAR-10 image classification.

## How It Works

Each weight `w_ij` is paired with a learnable `gate_score_ij`. During the forward pass:

```
gate        = sigmoid(gate_score)       # ∈ (0, 1)
pruned_weight = weight × gate           # element-wise
output      = input @ pruned_weight.T + bias
```

The total loss combines standard classification loss with an L1 sparsity penalty:

```
Total Loss = CrossEntropyLoss(predictions, targets) + λ × Σ gate_ij
```

The L1 penalty creates constant gradient pressure that drives gates to exactly zero — effectively removing those weights from the network.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Full experiment (6 lambda values, 25 epochs each)
python train.py

# Custom run
python train.py --lambdas 0.0001 0.001 0.01 --epochs 30 --lr 0.001

# Quick smoke test
python train.py --epochs 3 --lambdas 0.001 0.01 --quick
```

## Results

See `results/` directory for:
- Per-λ gate distribution histograms
- Training loss curves (total, classification, sparsity)
- Sparsity vs accuracy trade-off plot
- Confusion matrix for best model
- Full results in `experiment_results.json`

See `report.md` for detailed analysis.

## Project Structure

```
self-pruning-nn/
├── train.py                  # Entry point (argparse CLI)
├── model/
│   ├── prunable_layer.py     # PrunableLinear — core implementation
│   └── network.py            # SelfPruningNet architecture
├── utils/
│   ├── trainer.py            # Training loop
│   ├── evaluate.py           # Evaluation, benchmarking, hard pruning
│   └── plots.py              # All visualisations
├── report.md                 # Case study analysis
└── requirements.txt
```
