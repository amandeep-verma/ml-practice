"""
========================================================
  📘 PHASE 2A — LINEAR REGRESSION (Your First ML Model!)
========================================================
  Run this file:  python3 04_linear_regression.py

  We'll build linear regression TWO ways:
    1. From scratch (to understand the math)
    2. With scikit-learn (the real-world way)

  Install:  pip3 install numpy matplotlib scikit-learn
========================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

print("=" * 50)
print("LINEAR REGRESSION — From Math to Code")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 1. GENERATE DATA (Simulating house prices)
# ──────────────────────────────────────────────────────
print("\n--- 1. Generating Data ---")

np.random.seed(42)
# House size (sq ft) — our feature
X = np.random.uniform(600, 3500, 200).reshape(-1, 1)
# Price ($K) = 50 + 0.12 * size + noise
y = 50 + 0.12 * X.flatten() + np.random.normal(0, 30, 200)

print(f"Number of houses: {len(X)}")
print(f"Size range: {X.min():.0f} - {X.max():.0f} sq ft")
print(f"Price range: ${y.min():.0f}K - ${y.max():.0f}K")


# ──────────────────────────────────────────────────────
# 2. FROM SCRATCH — Understanding the Math
# ──────────────────────────────────────────────────────
print("\n--- 2. Linear Regression FROM SCRATCH ---")
print("""
The equation:  y = w * x + b
  - w (weight/slope): how much y changes per unit of x
  - b (bias/intercept): the starting value when x = 0

We find w and b using the "Normal Equation":
  w = Σ((x - x̄)(y - ȳ)) / Σ((x - x̄)²)
  b = ȳ - w * x̄
""")

# Flatten for manual calculation
X_flat = X.flatten()

# ✅ EXERCISE: Implement linear regression from scratch
# Step 1: Calculate means
x_mean = None  # 👈 YOUR CODE HERE
y_mean = None  # 👈 YOUR CODE HERE

# Step 2: Calculate weight (slope)
# w = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean)^2)
w = None  # 👈 YOUR CODE HERE

# Step 3: Calculate bias (intercept)
# b = y_mean - w * x_mean
b = None  # 👈 YOUR CODE HERE

# Uncomment after implementing:
# print(f"From scratch: y = {w:.4f} * x + {b:.2f}")
# predictions_scratch = w * X_flat + b
# mse_scratch = np.mean((y - predictions_scratch) ** 2)
# print(f"MSE (scratch): {mse_scratch:.2f}")


# ──────────────────────────────────────────────────────
# 3. WITH SCIKIT-LEARN (The Professional Way)
# ──────────────────────────────────────────────────────
print("\n--- 3. Linear Regression with Scikit-Learn ---")

# Step 1: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# Step 2: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)
print(f"\nModel: y = {model.coef_[0]:.4f} * x + {model.intercept_:.2f}")

# Step 3: Make predictions
y_pred = model.predict(X_test)

# Step 4: Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nPerformance on TEST data:")
print(f"  MSE  (Mean Squared Error): {mse:.2f}")
print(f"  RMSE (Root MSE):           {np.sqrt(mse):.2f}")
print(f"  R²   (how much variance explained): {r2:.4f}")
print(f"  → The model explains {r2 * 100:.1f}% of price variation")


# ──────────────────────────────────────────────────────
# 4. VISUALIZE THE RESULTS
# ──────────────────────────────────────────────────────
print("\n--- 4. Visualizing ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Data + regression line
axes[0].scatter(X_train, y_train, alpha=0.5, color="#4CAF50", label="Train", s=30)
axes[0].scatter(X_test, y_test, alpha=0.5, color="#FF5722", label="Test", s=30)
X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
axes[0].plot(X_line, model.predict(X_line), color="#2196F3", linewidth=2, label="Prediction")
axes[0].set_xlabel("House Size (sq ft)")
axes[0].set_ylabel("Price ($K)")
axes[0].set_title("Linear Regression Fit")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Predicted vs Actual (ideal = diagonal line)
axes[1].scatter(y_test, y_pred, alpha=0.6, color="#9C27B0", edgecolors="white", s=50)
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], "r--", linewidth=2, label="Perfect prediction")
axes[1].set_xlabel("Actual Price ($K)")
axes[1].set_ylabel("Predicted Price ($K)")
axes[1].set_title(f"Predicted vs Actual (R² = {r2:.3f})")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plot_linear_regression.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_linear_regression.png")


# ──────────────────────────────────────────────────────
# 5. EXERCISES
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXERCISES")
print("=" * 50)
print("""
✅ EXERCISE 1: Make a prediction
   What price would the model predict for a 2000 sq ft house?
   Hint: model.predict(np.array([[2000]]))

✅ EXERCISE 2: Multi-feature regression
   Add more features (bedrooms, age) and see if R² improves:
   - X_multi with columns: [size, bedrooms, age]
   - Create with np.column_stack([size, bedrooms, age])

✅ EXERCISE 3: Polynomial regression
   Try fitting a polynomial (y = w2*x² + w1*x + b):
   - from sklearn.preprocessing import PolynomialFeatures
   - poly = PolynomialFeatures(degree=2)
   - X_poly = poly.fit_transform(X_train)
""")

# ✅ EXERCISE 1: Predict price of a 2000 sq ft house
predicted_price = None  # 👈 YOUR CODE HERE
# print(f"Predicted price for 2000 sq ft: ${predicted_price[0]:.2f}K")


print("\n✅ File ran successfully!")
