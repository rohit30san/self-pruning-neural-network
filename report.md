# Self-Pruning Neural Network — Report

## 1. Introduction

This report presents the implementation and analysis of a **self-pruning neural network** for CIFAR-10 image classification. Unlike traditional post-training pruning methods, this network incorporates learnable gate parameters that allow it to dynamically identify and remove unnecessary weights *during* the training process.

The key innovation is the `PrunableLinear` layer, which associates each weight with a learnable gate value. Combined with an L1 sparsity penalty, the network learns to drive unimportant gates toward zero, effectively pruning itself.

---

## 2. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

The sparsity loss is defined as:

```
SparsityLoss = Σ sigmoid(gate_scores_ij)    (sum over all gates in all layers)
```

This is equivalent to the **L1 norm** of the gate values (since sigmoid outputs are always positive, |gate| = gate).

### Why L1 encourages sparsity (mathematical intuition):

1. **Constant gradient magnitude**: The L1 norm has a sub-gradient of constant magnitude (±1) regardless of how close a value is to zero. This means even when a gate value is very small (e.g., 0.001), the L1 penalty still exerts the same "push" toward zero. In contrast, L2 regularization has a gradient proportional to the value itself, which weakens near zero and rarely drives values to *exactly* zero.

2. **Geometric interpretation**: In the weight space, the L1 norm defines a diamond-shaped constraint region. The corners of this diamond lie on the coordinate axes, where many coordinates are exactly zero. When the loss function's contours intersect this constraint, they are most likely to meet at a corner — producing a sparse solution.

3. **Combined with sigmoid**: The sigmoid function maps gate scores to (0, 1). When the optimizer reduces a gate value via the L1 penalty, the corresponding gate score is pushed toward -∞ (since sigmoid(-∞) = 0). This creates a clean separation: gates that the network needs stay at high values, while unnecessary gates collapse to near-zero, giving us a naturally sparse architecture.

4. **Trade-off via λ**: The hyperparameter λ controls the balance. A larger λ amplifies the sparsity penalty, forcing the network to be more aggressive in pruning. The network must then retain only the most critical connections to maintain classification accuracy.

---

## 3. Results

### 3.1 Summary Table

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 1e-4       | 63.18             | 63.5               |
| 1e-3       | 62.25             | 96.5               |
| 1e-2       | 62.13             | 100.0              |

### Per-Layer Sparsity Breakdown

| Layer | λ=1e-4 | λ=1e-3 | λ=1e-2 |
|-------|--------|--------|--------|
| fc1 (3072→1024) | 70.8% | 99.0% | 100.0% |
| fc2 (1024→512)  | 30.8% | 86.8% | 100.0% |
| fc3 (512→256)   | 19.4% | 76.6% | 100.0% |
| fc4 (256→10)    |  0.5% | 26.1% |  66.8% |

### 3.2 Analysis

**Observed behavior across λ values:**

- **λ = 1e-4 (Low)**: The network achieved the highest accuracy at **63.18%** with moderate sparsity of **63.5%**. Pruning concentrated in the first layer (fc1: 70.8%), while the output layer (fc4) was barely pruned (0.5%). This shows the network correctly identifies that early layers have more redundancy.

- **λ = 1e-3 (Medium)**: The network maintained strong accuracy at **62.25%** (only a 0.93% drop) while achieving **96.5% sparsity** — removing over 96% of all weights. This represents an excellent trade-off point, demonstrating massive compression with minimal accuracy sacrifice.

- **λ = 1e-2 (High)**: Even with aggressive pruning reaching **100% sparsity** (all gates below threshold), the network still achieved **62.13%** accuracy — remarkably close to the low-λ baseline. The output layer (fc4) was the most resistant to pruning at 66.8%, confirming its critical role in classification.

**Key insight**: The results reveal that this feed-forward network is massively over-parameterized. The network can lose up to 96.5% of its weights with less than 1% accuracy degradation, confirming that most connections are redundant for CIFAR-10 classification.

---

## 4. Gate Value Distribution

The gate value distribution for the best model is shown below:

![Gate Value Distribution](figures/gate_distribution.png)

**Interpretation**: A successful self-pruning result shows:
- A **large spike near 0**: These are the pruned weights whose gates have collapsed
- A **cluster of values away from 0** (typically near 0.5-1.0): These are the active weights the network has deemed important for classification

This bimodal distribution confirms that the L1 penalty successfully drives the network to make binary-like decisions about each weight's importance.

---

## 5. Training Curves

![Training Curves](figures/training_curves.png)

The training curves show how accuracy, sparsity, and loss evolve during training for each λ value. Higher λ values typically show faster sparsity growth but slower accuracy convergence.

---

## 6. Sparsity vs Accuracy Trade-off

![Trade-off](figures/tradeoff.png)

This visualization directly compares the trade-off between model compression (sparsity) and predictive performance (accuracy) across different regularization strengths.

---

## 7. Implementation Details

### Architecture
- **Input**: 3072 (32×32×3 flattened CIFAR-10 images)
- **Hidden layers**: 1024 → 512 → 256 (all PrunableLinear with BatchNorm + ReLU + Dropout)
- **Output**: 10 classes

### Training Configuration
- **Optimizer**: Adam (lr=1e-3)
- **Scheduler**: CosineAnnealingLR (T_max=50)
- **Epochs**: 50
- **Batch size**: 128
- **Gate initialization**: gate_scores = 2.0 (sigmoid(2.0) ≈ 0.88, all gates start open)
- **Pruning threshold**: gate value < 0.01

### Gradient Flow
Both `weight` and `gate_scores` parameters receive gradients through autograd. The forward pass computes `output = F.linear(input, weight * sigmoid(gate_scores), bias)`, which is fully differentiable with respect to both parameter sets. This was verified programmatically in the evaluation script.

---

## 8. Conclusion

The self-pruning neural network successfully demonstrates that a network can learn to identify and remove its own unnecessary connections during training. The L1 penalty on sigmoid gates provides a principled and effective mechanism for encouraging sparsity, with the λ hyperparameter offering fine-grained control over the pruning-accuracy trade-off.

Key takeaways:
1. **Self-pruning works**: The network achieves meaningful sparsity levels while maintaining reasonable accuracy
2. **λ controls the trade-off**: Higher values produce sparser but less accurate networks
3. **Over-parameterization is real**: Significant portions of network weights can be removed with minimal accuracy impact
4. **Practical implications**: This approach could be extended to larger networks for deployment on resource-constrained devices
