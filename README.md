# Self-Pruning Neural Network

A neural network that **learns to prune itself during training** using learnable gate parameters on CIFAR-10. Instead of post-training pruning, the network dynamically identifies and removes its weakest connections while training.

## Concept

Each weight in the network has a corresponding learnable **gate** (a scalar in [0, 1]). During training, an L1 sparsity penalty encourages unnecessary gates to collapse to zero, effectively pruning those weights. The result is a sparse network retaining only its most important connections.

```
Total Loss = CrossEntropyLoss + λ × SparsityLoss
```

Where `SparsityLoss = Σ sigmoid(gate_scores)` across all prunable layers.

## Project Structure

```
├── self_pruning_network.py   # Complete implementation (model, training, evaluation)
├── report.md                 # Analysis report with results and explanations
├── requirements.txt          # Python dependencies
├── figures/                  # Generated plots (after running)
│   ├── gate_distribution.png
│   ├── training_curves.png
│   └── tradeoff.png
└── README.md
```

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/self-pruning-neural-network.git
cd self-pruning-neural-network

# Install dependencies
pip install -r requirements.txt

# For CUDA support (recommended), install PyTorch with CUDA:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Requirements**: Python 3.8+, PyTorch 2.0+, torchvision, matplotlib, numpy

## Usage

```bash
python self_pruning_network.py
```

The script will:
1. Download CIFAR-10 automatically (first run only)
2. Train three models with λ = {1e-4, 1e-3, 1e-2}
3. Generate visualization plots in `figures/`
4. Print a results summary table

**Expected runtime**: ~5-10 min per λ on GPU, ~30-45 min per λ on CPU.

## Architecture

```
Flatten(32×32×3 = 3072)
  → PrunableLinear(3072, 1024) → BatchNorm → ReLU → Dropout(0.2)
  → PrunableLinear(1024, 512)  → BatchNorm → ReLU → Dropout(0.2)
  → PrunableLinear(512, 256)   → BatchNorm → ReLU → Dropout(0.1)
  → PrunableLinear(256, 10)
```

### PrunableLinear Layer

Custom `nn.Module` replacing `nn.Linear`:
- **Parameters**: `weight`, `bias`, `gate_scores`
- **Forward**: `output = F.linear(input, weight × sigmoid(gate_scores), bias)`
- Gradients flow through both `weight` and `gate_scores`

## Key Results

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 1e-4       | 63.18             | 63.5               |
| 1e-3       | 62.25             | 96.5               |
| 1e-2       | 62.13             | 100.0              |

The network achieves **96.5% sparsity with only ~1% accuracy loss** (λ=1e-3), demonstrating massive over-parameterization in standard architectures.

## License

MIT
