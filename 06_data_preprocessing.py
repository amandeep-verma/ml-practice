"""
========================================================
  📘 PHASE 3 — DATA PREPROCESSING & FEATURE ENGINEERING
========================================================
  Run this file:  python3 06_data_preprocessing.py

  Real-world data is MESSY. This file teaches you how to
  clean and transform data before feeding it to ML models.

  Install:  pip3 install numpy pandas scikit-learn
========================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 50)
print("DATA PREPROCESSING — Cleaning Real-World Data")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 1. CREATE A MESSY DATASET (simulates real data)
# ──────────────────────────────────────────────────────
print("\n--- 1. Our Messy Dataset ---")

np.random.seed(42)
n = 200

df = pd.DataFrame({
    "age":        np.random.choice([25, 30, 35, 40, 45, 50, np.nan], n),
    "salary":     np.random.choice([30000, 50000, 70000, 90000, 120000, np.nan], n),
    "city":       np.random.choice(["New York", "London", "Tokyo", "Paris", None], n),
    "experience": np.random.choice([1, 3, 5, 8, 12, 15, np.nan], n),
    "education":  np.random.choice(["High School", "Bachelor", "Master", "PhD"], n),
    "purchased":  np.random.choice([0, 1], n),  # target: did they buy?
})

print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nData types:\n{df.dtypes}")


# ──────────────────────────────────────────────────────
# 2. HANDLING MISSING DATA
# ──────────────────────────────────────────────────────
print("\n\n--- 2. Handling Missing Data ---")

print("""
📖 Strategies for Missing Data:
   1. Drop rows with missing values (loses data!)
   2. Fill with mean/median (for numbers)
   3. Fill with mode (most frequent value, for categories)
   4. Fill with a constant (e.g., "Unknown")
""")

# Strategy 1: Drop rows (bad if you have few rows)
df_dropped = df.dropna()
print(f"After dropping NaN rows: {len(df_dropped)} rows (lost {len(df) - len(df_dropped)})")

# Strategy 2 & 3: Fill missing values
df_filled = df.copy()
df_filled["age"].fillna(df_filled["age"].median(), inplace=True)
df_filled["salary"].fillna(df_filled["salary"].median(), inplace=True)
df_filled["experience"].fillna(df_filled["experience"].median(), inplace=True)
df_filled["city"].fillna("Unknown", inplace=True)
print(f"\nAfter filling: {df_filled.isnull().sum().sum()} missing values remaining")

# ✅ EXERCISE 2.1: Use SimpleImputer to fill numeric columns with mean
imputer = SimpleImputer(strategy="mean")
df_imputed = df.copy()
df_imputed[["age", "salary", "experience"]] = imputer.fit_transform(
    df[["age", "salary", "experience"]]
)
print(f"After SimpleImputer: {df_imputed[['age', 'salary', 'experience']].isnull().sum().sum()} missing")


# ──────────────────────────────────────────────────────
# 3. ENCODING CATEGORICAL VARIABLES
# ──────────────────────────────────────────────────────
print("\n--- 3. Encoding Categorical Variables ---")

print("""
📖 ML models need NUMBERS, not strings. Two approaches:
   1. Label Encoding: "NYC"→0, "London"→1, "Tokyo"→2
      ⚠️  Implies order! Only use for ordinal data.
   2. One-Hot Encoding: "NYC"→[1,0,0], "London"→[0,1,0]
      ✅  No ordering implied. Best for nominal data.
""")

# Label Encoding (for ordinal data like education level)
le = LabelEncoder()
df_filled["education_encoded"] = le.fit_transform(df_filled["education"])
print("Label Encoding (education):")
for label, encoded in zip(le.classes_, le.transform(le.classes_)):
    print(f"  {label:15s} → {encoded}")

# One-Hot Encoding (for nominal data like city)
city_dummies = pd.get_dummies(df_filled["city"], prefix="city")
print(f"\nOne-Hot Encoding (city) — first 3 rows:")
print(city_dummies.head(3))

# ✅ EXERCISE 3.1: One-hot encode the "education" column
edu_dummies = pd.get_dummies(df_filled["education"], prefix="edu")
print(f"Education dummies:\n{edu_dummies.head(3)}")


# ──────────────────────────────────────────────────────
# 4. FEATURE SCALING
# ──────────────────────────────────────────────────────
print("\n--- 4. Feature Scaling ---")

print("""
📖 Why Scale Features?
   Age is 25-50, Salary is 30K-120K. Without scaling, salary
   dominates distance-based algorithms (KNN, SVM).

   Two methods:
   1. StandardScaler: mean=0, std=1 (most common)
   2. MinMaxScaler:   range [0, 1]
""")

numeric_cols = ["age", "salary", "experience"]
numeric_data = df_filled[numeric_cols]

# StandardScaler
std_scaler = StandardScaler()
std_scaled = pd.DataFrame(
    std_scaler.fit_transform(numeric_data),
    columns=[f"{c}_std" for c in numeric_cols]
)

# MinMaxScaler
mm_scaler = MinMaxScaler()
mm_scaled = pd.DataFrame(
    mm_scaler.fit_transform(numeric_data),
    columns=[f"{c}_mm" for c in numeric_cols]
)

print("Before scaling:")
print(numeric_data.describe().loc[["mean", "std", "min", "max"]].round(2))
print("\nAfter StandardScaler:")
print(std_scaled.describe().loc[["mean", "std", "min", "max"]].round(2))
print("\nAfter MinMaxScaler:")
print(mm_scaled.describe().loc[["mean", "std", "min", "max"]].round(2))


# ──────────────────────────────────────────────────────
# 5. PUTTING IT ALL TOGETHER — SKLEARN PIPELINE
# ──────────────────────────────────────────────────────
print("\n--- 5. Scikit-Learn Pipeline (The Pro Way) ---")

print("""
📖 A Pipeline chains preprocessing + model into ONE object.
   This prevents data leakage and makes code cleaner.
""")

# Prepare features and target
X = df[["age", "salary", "experience", "education"]].copy()
y = df["purchased"].values

# Encode education manually (ordinal)
edu_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
X["education"] = X["education"].map(edu_map)

# Define preprocessing for numeric columns
numeric_features = ["age", "salary", "experience"]
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Define preprocessing for categorical columns
categorical_features = ["education"]
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
])

# Combine everything
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# Full pipeline: preprocess → model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
])

# Train and evaluate
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
print(f"\nPipeline accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("(This is random data, so accuracy won't be great — the point is the workflow!)")


# ──────────────────────────────────────────────────────
# 6. EXERCISES
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXERCISES")
print("=" * 50)

"""
✅ EXERCISE 1: Detect and handle outliers
   - Use the IQR method: outlier if value < Q1 - 1.5*IQR or > Q3 + 1.5*IQR
   - Find outliers in the "salary" column
   - Replace them with the median

✅ EXERCISE 2: Create new features (Feature Engineering)
   - Add "salary_per_year_exp" = salary / experience
   - Add "is_senior" = 1 if experience > 10, else 0
   - Retrain the pipeline and compare accuracy

✅ EXERCISE 3: Try different imputation strategies
   - Compare "mean" vs "median" vs "most_frequent" imputation
   - Use cross_val_score to see which works best
"""

print("\n✅ File ran successfully! Complete the exercises above.")
