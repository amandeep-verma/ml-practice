"""
========================================================
  📘 PHASE 1C — DATA VISUALIZATION WITH MATPLOTLIB
========================================================
  Run this file:  python3 03_visualization.py

  Visualization is essential for understanding data
  before building ML models. This is called EDA
  (Exploratory Data Analysis).

  Install:  pip3 install matplotlib seaborn
========================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("📊 Generating visualizations...\n")

# ──────────────────────────────────────────────────────
# 1. LINE PLOT — Understanding trends
# ──────────────────────────────────────────────────────
print("--- 1. Line Plot ---")

# Simulate training loss over epochs (you'll see this A LOT in ML)
np.random.seed(42)
epochs = range(1, 51)
training_loss = 2.5 * np.exp(-0.08 * np.array(list(epochs))) + np.random.normal(0, 0.05, 50)
validation_loss = 2.5 * np.exp(-0.06 * np.array(list(epochs))) + np.random.normal(0, 0.08, 50)

plt.figure(figsize=(10, 5))
plt.plot(epochs, training_loss, label="Training Loss", color="#2196F3", linewidth=2)
plt.plot(epochs, validation_loss, label="Validation Loss", color="#FF5722", linewidth=2, linestyle="--")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Training Progress")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plot_01_training_loss.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_01_training_loss.png")


# ──────────────────────────────────────────────────────
# 2. SCATTER PLOT — Visualizing relationships
# ──────────────────────────────────────────────────────
print("--- 2. Scatter Plot ---")

# Simulate house data: size vs price
np.random.seed(42)
house_size = np.random.uniform(500, 3500, 100)
house_price = 50 + 0.12 * house_size + np.random.normal(0, 40, 100)

plt.figure(figsize=(10, 5))
plt.scatter(house_size, house_price, alpha=0.6, color="#4CAF50", edgecolors="white", s=60)
plt.xlabel("House Size (sq ft)")
plt.ylabel("Price ($K)")
plt.title("House Size vs Price (Linear Relationship)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plot_02_scatter.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_02_scatter.png")


# ──────────────────────────────────────────────────────
# 3. HISTOGRAM — Understanding distributions
# ──────────────────────────────────────────────────────
print("--- 3. Histogram ---")

np.random.seed(42)
test_scores = np.random.normal(75, 10, 500)  # mean=75, std=10

plt.figure(figsize=(10, 5))
plt.hist(test_scores, bins=30, color="#9C27B0", alpha=0.7, edgecolor="white")
plt.axvline(test_scores.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {test_scores.mean():.1f}")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.title("Distribution of Test Scores (Normal Distribution)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plot_03_histogram.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_03_histogram.png")


# ──────────────────────────────────────────────────────
# 4. BAR CHART — Comparing categories
# ──────────────────────────────────────────────────────
print("--- 4. Bar Chart ---")

models = ["Linear Reg", "Decision Tree", "Random Forest", "SVM", "KNN"]
accuracies = [0.72, 0.81, 0.91, 0.85, 0.78]
colors = ["#FF6384", "#36A2EB", "#4CAF50", "#FF9F40", "#9966FF"]

plt.figure(figsize=(10, 5))
bars = plt.bar(models, accuracies, color=colors, edgecolor="white", linewidth=1.5)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{acc:.0%}", ha="center", fontweight="bold")
plt.ylabel("Accuracy")
plt.title("Model Comparison")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("plot_04_bar_chart.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_04_bar_chart.png")


# ──────────────────────────────────────────────────────
# 5. SUBPLOTS — Multiple plots in one figure
# ──────────────────────────────────────────────────────
print("--- 5. Subplots ---")

np.random.seed(42)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Feature Distributions (EDA)", fontsize=14, fontweight="bold")

feature_names = ["Feature A", "Feature B", "Feature C", "Feature D"]
for i, ax in enumerate(axes.flat):
    data = np.random.normal(loc=i * 2, scale=1 + i * 0.5, size=300)
    ax.hist(data, bins=25, alpha=0.7, color=colors[i], edgecolor="white")
    ax.set_title(feature_names[i])
    ax.axvline(data.mean(), color="red", linestyle="--", alpha=0.7)

plt.tight_layout()
plt.savefig("plot_05_subplots.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_05_subplots.png")


# ──────────────────────────────────────────────────────
# ✅ EXERCISES — Create your own plots!
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("YOUR EXERCISES")
print("=" * 50)

"""
✅ EXERCISE 1: Create a scatter plot with TWO classes
   - Generate 50 points centered at (2, 2) for class "A"
   - Generate 50 points centered at (6, 6) for class "B"
   - Color them differently, add a legend
   - This simulates a classification dataset!

✅ EXERCISE 2: Create a correlation heatmap
   - Generate a DataFrame with 5 random columns
   - Use df.corr() to get the correlation matrix
   - Use plt.imshow() or seaborn.heatmap() to visualize it

✅ EXERCISE 3: Create a "before and after" subplot
   - Left plot: raw, noisy data
   - Right plot: same data after smoothing (use rolling mean)
"""

# EXERCISE 1 — Uncomment and complete:
# np.random.seed(42)
# class_a_x = np.random.normal(2, 1, 50)
# class_a_y = np.random.normal(2, 1, 50)
# class_b_x = np.random.normal(6, 1, 50)
# class_b_y = np.random.normal(6, 1, 50)
# plt.figure(figsize=(8, 6))
# 👈 YOUR CODE HERE — plot both classes with different colors
# plt.savefig("plot_exercise1.png", dpi=100)
# plt.close()
# print("  ✅ Saved: plot_exercise1.png")


print("\n🎨 All example plots generated! Check the PNG files in this directory.")
print("Now try the exercises at the bottom of the file.")
