"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
A neural network that learns to prune itself during training using
learnable gate parameters. Each weight has a corresponding gate (0-1)
that can effectively remove unnecessary connections.

Author: Rohit
Case Study: Tredence Analytics -- AI Engineering Intern
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# PART 1: PrunableLinear Layer
# ============================================================================

class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters for self-pruning.

    Each weight w_ij has a corresponding gate score g_ij. During the forward
    pass, gates are computed as sigmoid(g_ij) in [0, 1], and the effective
    weight becomes w_ij * sigmoid(g_ij). When a gate approaches 0, the
    corresponding weight is effectively pruned from the network.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias parameters (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

        # Gate scores: learnable parameters that control pruning.
        # Initialized to +2.0 so that sigmoid(2.0) ~= 0.88, meaning all
        # weights start mostly active and the network learns what to prune.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._initialize_parameters()

    def _initialize_parameters(self):
        """Initialize weights with Kaiming uniform, bias with uniform, and
        gate scores with a positive value so all gates start open."""
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        bound = 1 / (self.in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)
        # Start gates open: sigmoid(2.0) ~= 0.88
        nn.init.constant_(self.gate_scores, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        1. Apply sigmoid to gate_scores to get gates in [0, 1]
        2. Element-wise multiply weights by gates to get pruned weights
        3. Perform standard linear transformation with pruned weights

        Gradients flow through both weight and gate_scores via autograd.
        """
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gate_values(self) -> torch.Tensor:
        """Return current gate values (sigmoid of gate_scores), detached."""
        return torch.sigmoid(self.gate_scores).detach()

    def get_sparsity(self, threshold: float = 1e-2) -> float:
        """Return the fraction of gates below the pruning threshold."""
        gates = self.get_gate_values()
        pruned = (gates < threshold).sum().item()
        total = gates.numel()
        return pruned / total

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"sparsity={self.get_sparsity():.1%}")


# ============================================================================
# PART 2: Self-Pruning Network Architecture
# ============================================================================

class SelfPruningNetwork(nn.Module):
    """
    Feed-forward neural network for CIFAR-10 using PrunableLinear layers.

    Architecture:
        Flatten(3072) -> PrunableLinear(3072, 1024) -> BN -> ReLU -> Dropout
                       -> PrunableLinear(1024, 512)  -> BN -> ReLU -> Dropout
                       -> PrunableLinear(512, 256)   -> BN -> ReLU -> Dropout
                       -> PrunableLinear(256, 10)

    The network includes BatchNorm and Dropout for training stability,
    which do not interfere with the pruning mechanism.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        # Prunable layers
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 10)
        # Batch normalization for stable training
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)
        # Dropout for regularization
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.dropout1(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout2(F.relu(self.bn2(self.fc2(x))))
        x = self.dropout3(F.relu(self.bn3(self.fc3(x))))
        x = self.fc4(x)
        return x

    def get_sparsity_loss(self) -> torch.Tensor:
        """
        Compute the L1 sparsity penalty over all gate values.

        This is the sum of sigmoid(gate_scores) across all PrunableLinear
        layers. Since sigmoid outputs are always positive, the L1 norm
        is simply the sum of all gate values.

        Returns:
            torch.Tensor: Scalar sparsity loss.
        """
        sparsity_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                sparsity_loss = sparsity_loss + gates.sum()
        return sparsity_loss

    def get_overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Compute the overall percentage of pruned weights across all layers."""
        total_pruned = 0
        total_weights = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gate_values()
                total_pruned += (gates < threshold).sum().item()
                total_weights += gates.numel()
        return (total_pruned / total_weights) * 100 if total_weights > 0 else 0.0

    def get_all_gate_values(self) -> np.ndarray:
        """Collect all gate values from all PrunableLinear layers as a flat numpy array."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gate_values().cpu().numpy().flatten())
        return np.concatenate(all_gates)

    def print_layer_sparsity(self):
        """Print per-layer sparsity statistics."""
        for name, module in self.named_modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gate_values()
                sparsity = module.get_sparsity()
                mean_gate = gates.mean().item()
                print(f"  {name}: sparsity={sparsity:.1%}, "
                      f"mean_gate={mean_gate:.4f}, "
                      f"shape={tuple(gates.shape)}")


# ============================================================================
# PART 3: Data Loading
# ============================================================================

def get_data_loaders(batch_size: int = 128):
    """
    Create CIFAR-10 train and test data loaders with standard augmentation.

    Training: RandomCrop(32, pad=4) + RandomHorizontalFlip + Normalize
    Testing:  Normalize only
    """
    # CIFAR-10 mean and std (per channel)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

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

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )
    return train_loader, test_loader


# ============================================================================
# PART 4: Training and Evaluation Functions
# ============================================================================

def evaluate(model: nn.Module, test_loader, device: torch.device) -> float:
    """Evaluate model accuracy on the test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def train_model(
    lambda_val: float,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: torch.device = None,
):
    """
    Train a self-pruning network on CIFAR-10.

    Args:
        lambda_val: Sparsity regularization strength (lambda).
            Higher values produce sparser networks at the cost of accuracy.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        lr: Learning rate for Adam optimizer.
        device: torch.device to use (auto-detected if None).

    Returns:
        model: Trained SelfPruningNetwork.
        history: Dict with lists of per-epoch metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*70}")
    print(f"Training with lambda = {lambda_val}")
    print(f"Device: {device} | Epochs: {epochs} | Batch size: {batch_size}")
    print(f"{'='*70}")

    # Data
    train_loader, test_loader = get_data_loaders(batch_size)

    # Model
    model = SelfPruningNetwork().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # Tracking metrics
    history = {
        "train_loss": [], "ce_loss": [], "sparsity_loss": [],
        "test_accuracy": [], "sparsity_level": [],
    }

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_sp = 0.0
        num_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            sparsity_loss = model.get_sparsity_loss()

            # Total loss = Classification loss + lambda * Sparsity loss
            total_loss = ce_loss + lambda_val * sparsity_loss

            # Backward pass (gradients flow through both weight and gate_scores)
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_ce += ce_loss.item()
            running_sp += sparsity_loss.item()
            num_batches += 1

        scheduler.step()

        # Epoch metrics
        avg_loss = running_loss / num_batches
        avg_ce = running_ce / num_batches
        avg_sp = running_sp / num_batches
        test_acc = evaluate(model, test_loader, device)
        sparsity = model.get_overall_sparsity()

        history["train_loss"].append(avg_loss)
        history["ce_loss"].append(avg_ce)
        history["sparsity_loss"].append(avg_sp)
        history["test_accuracy"].append(test_acc)
        history["sparsity_level"].append(sparsity)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, Sp: {avg_sp:.1f}) | "
                  f"Acc: {test_acc:.2f}% | "
                  f"Sparsity: {sparsity:.1f}% | "
                  f"Time: {elapsed:.0f}s")

    # Final summary
    elapsed = time.time() - start_time
    print(f"\n  Final Results (lambda={lambda_val}):")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Sparsity Level: {sparsity:.1f}%")
    print(f"  Training Time: {elapsed:.1f}s")
    model.print_layer_sparsity()

    return model, history


# ============================================================================
# PART 5: Visualization
# ============================================================================

def plot_gate_distribution(model, lambda_val, save_path="figures/gate_distribution.png"):
    """
    Plot the distribution of gate values for a trained model.

    A successful self-pruning network should show a large spike near 0
    (pruned weights) and a cluster of values away from 0 (active weights).
    """
    gates = model.get_all_gate_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full histogram
    axes[0].hist(gates, bins=100, color="#4A90D9", edgecolor="black",
                 alpha=0.85, density=True)
    axes[0].set_xlabel("Gate Value", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title(f"Gate Value Distribution (lambda={lambda_val})", fontsize=13)
    axes[0].axvline(x=0.01, color="red", linestyle="--", linewidth=1.5,
                    label="Pruning threshold (0.01)")
    axes[0].legend(fontsize=10)

    # Zoomed-in view near zero
    near_zero = gates[gates < 0.1]
    if len(near_zero) > 0:
        axes[1].hist(near_zero, bins=50, color="#E74C3C", edgecolor="black",
                     alpha=0.85)
        axes[1].set_xlabel("Gate Value", fontsize=12)
        axes[1].set_ylabel("Count", fontsize=12)
        axes[1].set_title("Zoomed: Gates < 0.1 (Pruned Region)", fontsize=13)
        axes[1].axvline(x=0.01, color="red", linestyle="--", linewidth=1.5,
                        label="Pruning threshold")
        axes[1].legend(fontsize=10)
    else:
        axes[1].text(0.5, 0.5, "No gates below 0.1",
                     ha="center", va="center", fontsize=14)
        axes[1].set_title("Zoomed: Gates < 0.1", fontsize=13)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved gate distribution plot -> {save_path}")


def plot_training_curves(all_histories, lambda_values, save_path="figures/training_curves.png"):
    """Plot accuracy and sparsity curves across epochs for all lambda values."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#2ECC71", "#3498DB", "#E74C3C", "#9B59B6"]

    for i, (lam, hist) in enumerate(zip(lambda_values, all_histories)):
        c = colors[i % len(colors)]
        epochs = range(1, len(hist["test_accuracy"]) + 1)

        axes[0].plot(epochs, hist["test_accuracy"], color=c, label=f"lambda={lam}", linewidth=2)
        axes[1].plot(epochs, hist["sparsity_level"], color=c, label=f"lambda={lam}", linewidth=2)
        axes[2].plot(epochs, hist["train_loss"], color=c, label=f"lambda={lam}", linewidth=2)

    axes[0].set_title("Test Accuracy vs Epoch", fontsize=13)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Sparsity Level vs Epoch", fontsize=13)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Sparsity (%)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Training Loss vs Epoch", fontsize=13)
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Total Loss")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved training curves -> {save_path}")


def plot_sparsity_accuracy_tradeoff(results, save_path="figures/tradeoff.png"):
    """Plot the sparsity vs accuracy trade-off across lambda values."""
    lambdas = [r["lambda"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    sparsities = [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    x = range(len(lambdas))
    width = 0.35

    bars1 = ax1.bar([i - width/2 for i in x], accuracies, width,
                    color="#3498DB", alpha=0.8, label="Test Accuracy")
    bars2 = ax2.bar([i + width/2 for i in x], sparsities, width,
                    color="#E74C3C", alpha=0.8, label="Sparsity")

    ax1.set_xlabel("Lambda (lambda)", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", color="#3498DB", fontsize=12)
    ax2.set_ylabel("Sparsity (%)", color="#E74C3C", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(l) for l in lambdas])
    ax1.set_title("Sparsity vs Accuracy Trade-off", fontsize=14)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center")

    # Add value labels on bars
    for bar, val in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    for bar, val in zip(bars2, sparsities):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved trade-off plot -> {save_path}")


# ============================================================================
# PART 6: Main Execution
# ============================================================================

def main():
    """
    Main entry point: trains the self-pruning network with three different
    lambda values, evaluates results, and generates all plots and reports.
    """
    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Lambda values: low, medium, high
    lambda_values = [1e-4, 1e-3, 1e-2]
    epochs = 50

    all_models = []
    all_histories = []
    results = []

    # Train for each lambda value
    for lam in lambda_values:
        model, history = train_model(
            lambda_val=lam, epochs=epochs, device=device
        )
        all_models.append(model)
        all_histories.append(history)
        results.append({
            "lambda": lam,
            "accuracy": history["test_accuracy"][-1],
            "sparsity": history["sparsity_level"][-1],
        })

    # ---- Generate Visualizations ----
    print(f"\n{'='*70}")
    print("Generating visualizations...")
    print(f"{'='*70}")

    # 1. Gate distribution for the best model (highest accuracy among reasonably sparse)
    best_idx = max(range(len(results)),
                   key=lambda i: results[i]["accuracy"] - 0.1 * (100 - results[i]["sparsity"]))
    plot_gate_distribution(
        all_models[best_idx], lambda_values[best_idx],
        save_path="figures/gate_distribution.png"
    )

    # 2. Gate distributions for all lambda values
    for i, (model, lam) in enumerate(zip(all_models, lambda_values)):
        plot_gate_distribution(
            model, lam,
            save_path=f"figures/gate_distribution_lambda_{lam}.png"
        )

    # 3. Training curves comparison
    plot_training_curves(all_histories, lambda_values)

    # 4. Trade-off plot
    plot_sparsity_accuracy_tradeoff(results)

    # ---- Print Results Table ----
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Lambda':<15} {'Test Accuracy':<18} {'Sparsity Level':<18}")
    print(f"{'-'*50}")
    for r in results:
        print(f"{r['lambda']:<15.0e} {r['accuracy']:<18.2f} {r['sparsity']:<18.1f}")
    print(f"{'='*70}")

    # ---- Verify Gradient Flow ----
    print("\nGradient Flow Verification:")
    test_model = SelfPruningNetwork().to(device)
    dummy = torch.randn(2, 3, 32, 32, device=device)
    out = test_model(dummy)
    loss = out.sum()
    loss.backward()
    for name, param in test_model.named_parameters():
        if "gate_scores" in name:
            has_grad = param.grad is not None and param.grad.abs().sum() > 0
            print(f"  {name}: gradient flows = {has_grad}")

    print("\nAll done! Check the figures/ directory for plots.")
    print("See report.md for the full analysis.\n")


if __name__ == "__main__":
    main()
