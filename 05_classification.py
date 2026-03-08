"""
========================================================
  📘 PHASE 2B — CLASSIFICATION (Logistic Regression,
     Decision Trees, Random Forest, KNN)
========================================================
  Run this file:  python3 05_classification.py

  Classification = predicting a CATEGORY (not a number).
  Examples: spam/not spam, cat/dog, will customer churn?

  Install:  pip3 install numpy matplotlib scikit-learn
========================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)

print("=" * 50)
print("CLASSIFICATION — Predicting Categories")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 1. LOAD A REAL DATASET — Iris (classic ML dataset)
# ──────────────────────────────────────────────────────
print("\n--- 1. Loading the Iris Dataset ---")

iris = load_iris()
X, y = iris.data, iris.target

print(f"Features: {iris.feature_names}")
print(f"Classes:  {iris.target_names}")
print(f"Shape:    {X.shape} → {X.shape[0]} samples, {X.shape[1]} features")
print(f"Class distribution: {np.bincount(y)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train)} samples | Test: {len(X_test)} samples")

# Scale features (important for some algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ──────────────────────────────────────────────────────
# 2. TRAIN MULTIPLE MODELS & COMPARE
# ──────────────────────────────────────────────────────
print("\n--- 2. Training Models ---")

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
}

results = {}
for name, model in models.items():
    # Use scaled data for Logistic Regression and KNN (sensitive to scale)
    if name in ["Logistic Regression", "KNN (k=5)"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"  {name:25s} → Accuracy: {acc:.2%}")


# ──────────────────────────────────────────────────────
# 3. DETAILED EVALUATION — Best Model
# ──────────────────────────────────────────────────────
print("\n--- 3. Detailed Evaluation ---")

best_name = max(results, key=results.get)
print(f"\n🏆 Best model: {best_name} ({results[best_name]:.2%})")

# Classification Report (precision, recall, F1)
if best_name in ["Logistic Regression", "KNN (k=5)"]:
    y_pred_best = models[best_name].predict(X_test_scaled)
else:
    y_pred_best = models[best_name].predict(X_test)

print(f"\nClassification Report for {best_name}:")
print(classification_report(y_test, y_pred_best, target_names=iris.target_names))

print("""
📖 Key Metrics Explained:
  Precision: Of all predicted "setosa", how many were actually setosa?
  Recall:    Of all actual "setosa", how many did we correctly detect?
  F1-Score:  Harmonic mean of precision and recall (balanced metric)
""")


# ──────────────────────────────────────────────────────
# 4. CONFUSION MATRIX
# ──────────────────────────────────────────────────────
print("--- 4. Confusion Matrix ---")

cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(7, 5))
disp = ConfusionMatrixDisplay(cm, display_labels=iris.target_names)
disp.plot(ax=ax, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.savefig("plot_confusion_matrix.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_confusion_matrix.png")


# ──────────────────────────────────────────────────────
# 5. CROSS-VALIDATION (More reliable evaluation)
# ──────────────────────────────────────────────────────
print("\n--- 5. Cross-Validation ---")

print("""
📖 Why Cross-Validation?
   A single train/test split can be lucky or unlucky.
   Cross-validation tests on MULTIPLE splits and averages the results.
   5-fold CV = train on 80%, test on 20%, repeat 5 times with different splits.
""")

for name, model in models.items():
    if name in ["Logistic Regression", "KNN (k=5)"]:
        scores = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
    else:
        scores = cross_val_score(model, X, y, cv=5)
    print(f"  {name:25s} → {scores.mean():.2%} ± {scores.std():.2%}")


# ──────────────────────────────────────────────────────
# 6. MODEL COMPARISON PLOT
# ──────────────────────────────────────────────────────
print("\n--- 6. Model Comparison Plot ---")

colors = ["#FF6384", "#36A2EB", "#4CAF50", "#FF9F40"]
plt.figure(figsize=(10, 5))
bars = plt.bar(results.keys(), results.values(), color=colors, edgecolor="white", linewidth=1.5)
for bar, acc in zip(bars, results.values()):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{acc:.1%}", ha="center", fontweight="bold", fontsize=11)
plt.ylabel("Accuracy")
plt.title("Model Comparison on Iris Dataset")
plt.ylim(0, 1.1)
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("plot_model_comparison.png", dpi=100)
plt.close()
print("  ✅ Saved: plot_model_comparison.png")


# ──────────────────────────────────────────────────────
# 7. EXERCISES
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXERCISES")
print("=" * 50)

"""
✅ EXERCISE 1: Tune the Decision Tree
   Try different max_depth values (2, 3, 5, 10, None) and compare accuracy.
   Which depth works best? Why might unlimited depth be bad?

✅ EXERCISE 2: Tune KNN
   Try different k values (1, 3, 5, 7, 15) and plot accuracy vs k.
   What happens with k=1? With k=very large?

✅ EXERCISE 3: Try on a harder dataset
   Use make_classification() to create a noisy dataset:
   X, y = make_classification(n_samples=500, n_features=10,
                              n_informative=5, n_redundant=2,
                              random_state=42)
   Run all 4 models on it. Which one wins now?

✅ EXERCISE 4: Feature Importance (Random Forest)
   After training a Random Forest, check:
   rf_model.feature_importances_
   Which Iris feature is most important for classification?
"""

# EXERCISE 4 starter code:
# rf = RandomForestClassifier(n_estimators=100, random_state=42)
# rf.fit(X_train, y_train)
# importances = rf.feature_importances_
# for name, imp in zip(iris.feature_names, importances):
#     print(f"  {name}: {imp:.3f}")


print("\n✅ File ran successfully!")
