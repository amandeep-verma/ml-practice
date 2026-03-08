"""
========================================================
  📘 PHASE 4 — NEURAL NETWORK FROM SCRATCH + SKLEARN
========================================================
  Run this file:  python3 07_neural_network_intro.py

  Build a simple neural network from scratch using ONLY
  NumPy to understand what's happening under the hood,
  then compare with scikit-learn's MLPClassifier.

  Install:  pip3 install numpy matplotlib scikit-learn
========================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

print("=" * 50)
print("NEURAL NETWORKS — Understanding the Basics")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 1. THE DATASET — Two Moons (non-linear!)
# ──────────────────────────────────────────────────────
print("\n--- 1. Creating a Non-Linear Dataset ---")

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Samples: {len(X)} | Features: {X.shape[1]} | Classes: {np.unique(y)}")

# Visualize
plt.figure(figsize=(8, 5))
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
            alpha=0.6, label="Class 0", color="#4CAF50", edgecolors="white", s=40)
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
            alpha=0.6, label="Class 1", color="#FF5722", edgecolors="white", s=40)
plt.title("Two Moons Dataset (Non-Linear Boundary)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plot_moons_data.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_moons_data.png")


# ──────────────────────────────────────────────────────
# 2. NEURAL NETWORK FROM SCRATCH (NumPy only!)
# ──────────────────────────────────────────────────────
print("\n--- 2. Neural Network FROM SCRATCH ---")

print("""
📖 Architecture:
   Input (2 features) → Hidden Layer (16 neurons, ReLU) → Output (1 neuron, Sigmoid)

   Key Concepts:
   - Weights & Biases: Learnable parameters
   - Forward pass: Calculate predictions
   - Loss function: How wrong are we? (Binary Cross-Entropy)
   - Backward pass: Calculate gradients (how to adjust weights)
   - Gradient Descent: Update weights to reduce loss
""")


# Activation functions
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


class SimpleNeuralNetwork:
    """A 1-hidden-layer neural network built from scratch"""

    def __init__(self, input_size, hidden_size, learning_rate=0.1):
        np.random.seed(42)
        # Xavier initialization
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, 1) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, 1))
        self.lr = learning_rate
        self.losses = []

    def forward(self, X):
        """Forward pass: Input → Hidden → Output"""
        self.z1 = X @ self.W1 + self.b1     # Hidden layer linear
        self.a1 = relu(self.z1)              # Hidden layer activation (ReLU)
        self.z2 = self.a1 @ self.W2 + self.b2  # Output layer linear
        self.a2 = sigmoid(self.z2)           # Output layer activation (Sigmoid)
        return self.a2

    def compute_loss(self, y_true, y_pred):
        """Binary Cross-Entropy Loss"""
        m = len(y_true)
        epsilon = 1e-8  # prevent log(0)
        loss = -np.mean(y_true * np.log(y_pred + epsilon) +
                        (1 - y_true) * np.log(1 - y_pred + epsilon))
        return loss

    def backward(self, X, y_true):
        """Backward pass: compute gradients and update weights"""
        m = len(y_true)
        y_true = y_true.reshape(-1, 1)

        # Output layer gradients
        dz2 = self.a2 - y_true  # (m, 1)
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.mean(dz2, axis=0, keepdims=True)

        # Hidden layer gradients
        dz1 = (dz2 @ self.W2.T) * relu_derivative(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.mean(dz1, axis=0, keepdims=True)

        # Update weights (Gradient Descent)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=500, print_every=100):
        """Full training loop"""
        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)
            #  Compute loss
            loss = self.compute_loss(y, y_pred)
            self.losses.append(loss)
            # Backward pass
            self.backward(X, y)

            if (epoch + 1) % print_every == 0:
                acc = np.mean((y_pred.flatten() > 0.5) == y) * 100
                print(f"  Epoch {epoch + 1:4d} | Loss: {loss:.4f} | Accuracy: {acc:.1f}%")

    def predict(self, X):
        """Make predictions"""
        return (self.forward(X).flatten() > 0.5).astype(int)


# Train the from-scratch network
print("\nTraining from-scratch neural network...")
nn = SimpleNeuralNetwork(input_size=2, hidden_size=16, learning_rate=0.5)
nn.train(X_train, y_train, epochs=1000, print_every=200)

# Evaluate
y_pred_scratch = nn.predict(X_test)
acc_scratch = accuracy_score(y_test, y_pred_scratch)
print(f"\n🧠 From-scratch NN accuracy: {acc_scratch:.2%}")


# ──────────────────────────────────────────────────────
# 3. WITH SCIKIT-LEARN (MLPClassifier)
# ──────────────────────────────────────────────────────
print("\n--- 3. Neural Network with Scikit-Learn ---")

mlp = MLPClassifier(
    hidden_layer_sizes=(16,),
    activation="relu",
    max_iter=1000,
    random_state=42,
)
mlp.fit(X_train, y_train)
y_pred_sklearn = mlp.predict(X_test)
acc_sklearn = accuracy_score(y_test, y_pred_sklearn)
print(f"🤖 Scikit-learn MLP accuracy: {acc_sklearn:.2%}")
print(f"\nComparison: Scratch={acc_scratch:.2%} vs Sklearn={acc_sklearn:.2%}")


# ──────────────────────────────────────────────────────
# 4. VISUALIZE DECISION BOUNDARIES
# ──────────────────────────────────────────────────────
print("\n--- 4. Decision Boundary Visualization ---")


def plot_decision_boundary(predict_fn, X, y, title, filename):
    """Plot the decision boundary of a classifier"""
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = predict_fn(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlGn)
    plt.scatter(X[y == 0, 0], X[y == 0, 1], alpha=0.6, label="Class 0",
                color="#4CAF50", edgecolors="white", s=40)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], alpha=0.6, label="Class 1",
                color="#FF5722", edgecolors="white", s=40)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    plt.close()
    print(f"  ✅ Saved: {filename}")


plot_decision_boundary(nn.predict, X_test, y_test,
                       f"From-Scratch NN (acc={acc_scratch:.0%})",
                       "plot_nn_scratch_boundary.png")

plot_decision_boundary(mlp.predict, X_test, y_test,
                       f"Sklearn MLP (acc={acc_sklearn:.0%})",
                       "plot_nn_sklearn_boundary.png")


# ──────────────────────────────────────────────────────
# 5. TRAINING LOSS CURVE
# ──────────────────────────────────────────────────────
print("\n--- 5. Training Loss Curve ---")

plt.figure(figsize=(10, 5))
plt.plot(nn.losses, color="#2196F3", linewidth=1.5)
plt.xlabel("Epoch")
plt.ylabel("Loss (Binary Cross-Entropy)")
plt.title("Training Loss Over Time")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plot_nn_loss_curve.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_nn_loss_curve.png")


# ──────────────────────────────────────────────────────
# 6. EXERCISES
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXERCISES")
print("=" * 50)

"""
✅ EXERCISE 1: Change the hidden layer size
   Try hidden_size = 4, 8, 32, 64. How does it affect accuracy & loss curve?

✅ EXERCISE 2: Add a second hidden layer
   Modify SimpleNeuralNetwork to have 2 hidden layers.
   Architecture: Input(2) → Hidden1(16) → Hidden2(8) → Output(1)

✅ EXERCISE 3: Learning rate experiment
   Try lr = 0.01, 0.1, 0.5, 1.0
   Plot all loss curves on the same graph. What happens with lr too high/low?

✅ EXERCISE 4: Sklearn deep network
   mlp = MLPClassifier(hidden_layer_sizes=(64, 32, 16), ...)
   Does a deeper network help on this dataset?
"""

print("\n✅ File ran successfully!")
print("🧠 You just built a neural network from scratch. Next stop: PyTorch!")
