"""
========================================================
  📘 PHASE 1B — NUMPY & PANDAS FOR ML
========================================================
  Run this file:  python3 02_numpy_pandas.py

  NumPy and Pandas are the bread and butter of ML.
  Every dataset you touch will use these libraries.
  
  Install first:  pip3 install numpy pandas matplotlib
========================================================
"""

import numpy as np
import pandas as pd

# ══════════════════════════════════════════════════════
#  PART A — NUMPY (Numerical Computing)
# ══════════════════════════════════════════════════════
print("=" * 50)
print("PART A — NUMPY")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 1. CREATING ARRAYS
# ──────────────────────────────────────────────────────
print("\n--- 1. Creating Arrays ---")

# Example
arr = np.array([1, 2, 3, 4, 5])
print(f"Array: {arr}")
print(f"Shape: {arr.shape}, Dtype: {arr.dtype}")

# 2D array (like a dataset: rows = samples, columns = features)
matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])
print(f"\nMatrix:\n{matrix}")
print(f"Shape: {matrix.shape}")  # (3 rows, 3 columns)

# ✅ EXERCISE 1.1: Create a 4x3 array of zeros
zeros = None  # 👈 YOUR CODE HERE (hint: np.zeros)
# print(f"Zeros:\n{zeros}")

# ✅ EXERCISE 1.2: Create a 3x3 identity matrix
identity = None  # 👈 YOUR CODE HERE (hint: np.eye)
# print(f"Identity:\n{identity}")

# ✅ EXERCISE 1.3: Create an array of 10 evenly spaced numbers from 0 to 1
linspace_arr = None  # 👈 YOUR CODE HERE (hint: np.linspace)
# print(f"Linspace: {linspace_arr}")


# ──────────────────────────────────────────────────────
# 2. ARRAY OPERATIONS (Vectorized — no loops needed!)
# ──────────────────────────────────────────────────────
print("\n--- 2. Array Operations ---")

a = np.array([10, 20, 30, 40, 50])
b = np.array([1, 2, 3, 4, 5])

# Element-wise operations (much faster than Python loops)
print(f"a + b = {a + b}")
print(f"a * b = {a * b}")
print(f"a / b = {a / b}")
print(f"a ** 2 = {a ** 2}")

# ✅ EXERCISE 2.1: Compute the Euclidean distance between two points
point1 = np.array([1, 2, 3])
point2 = np.array([4, 5, 6])
# Formula: sqrt(sum((p1 - p2)^2))
distance = None  # 👈 YOUR CODE HERE
# print(f"Distance: {distance}")  # Expected: ~5.196

# ✅ EXERCISE 2.2: Normalize array to have mean=0, std=1 (standardization)
data = np.array([50, 60, 70, 80, 90])
# Formula: (x - mean) / std
standardized = None  # 👈 YOUR CODE HERE
# print(f"Standardized: {standardized}")
# print(f"Check — Mean: {standardized.mean():.4f}, Std: {standardized.std():.4f}")


# ──────────────────────────────────────────────────────
# 3. INDEXING & SLICING (Selecting data)
# ──────────────────────────────────────────────────────
print("\n--- 3. Indexing & Slicing ---")

# Think of this as a mini dataset: 5 samples, 4 features each
dataset = np.array([
    [5.1, 3.5, 1.4, 0.2],  # sample 0
    [4.9, 3.0, 1.4, 0.2],  # sample 1
    [6.2, 3.4, 5.4, 2.3],  # sample 2
    [5.9, 3.0, 5.1, 1.8],  # sample 3
    [6.0, 2.2, 5.0, 1.5],  # sample 4
])
print(f"Dataset shape: {dataset.shape}")

# Example: Get first sample
print(f"First sample: {dataset[0]}")
# Example: Get all values of feature 2 (column index 2)
print(f"Feature 2 (all samples): {dataset[:, 2]}")

# ✅ EXERCISE 3.1: Get the last 2 samples
last_two = None  # 👈 YOUR CODE HERE
# print(f"Last two samples:\n{last_two}")

# ✅ EXERCISE 3.2: Get features 0 and 1 for all samples
first_two_features = None  # 👈 YOUR CODE HERE
# print(f"First two features:\n{first_two_features}")

# ✅ EXERCISE 3.3: Boolean indexing — get samples where feature 0 > 5.5
big_samples = None  # 👈 YOUR CODE HERE (hint: dataset[dataset[:, 0] > 5.5])
# print(f"Samples with feature 0 > 5.5:\n{big_samples}")


# ──────────────────────────────────────────────────────
# 4. USEFUL ML FUNCTIONS
# ──────────────────────────────────────────────────────
print("\n--- 4. Useful ML Functions ---")

scores = np.array([88, 92, 79, 93, 85, 91, 76, 98, 84, 90])

print(f"Mean:   {scores.mean()}")
print(f"Std:    {scores.std():.2f}")
print(f"Min:    {scores.min()}")
print(f"Max:    {scores.max()}")
print(f"Argmax: {scores.argmax()} (index of max value)")

# ✅ EXERCISE 4.1: Compute the dot product of two vectors
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
dot_product = None  # 👈 YOUR CODE HERE (hint: np.dot or v1 @ v2)
# print(f"Dot product: {dot_product}")  # Expected: 32

# ✅ EXERCISE 4.2: Generate a random dataset of 100 samples with 5 features
# (this simulates creating fake data for testing)
np.random.seed(42)  # For reproducibility
random_data = None  # 👈 YOUR CODE HERE (hint: np.random.randn)
# print(f"Random data shape: {random_data.shape}")  # Expected: (100, 5)
# print(f"First 3 samples:\n{random_data[:3]}")


# ══════════════════════════════════════════════════════
#  PART B — PANDAS (Data Analysis)
# ══════════════════════════════════════════════════════
print("\n\n" + "=" * 50)
print("PART B — PANDAS")
print("=" * 50)

# ──────────────────────────────────────────────────────
# 5. CREATING DATAFRAMES
# ──────────────────────────────────────────────────────
print("\n--- 5. Creating DataFrames ---")

# Example: Create from a dictionary (most common way)
df = pd.DataFrame({
    "Name":       ["Alice", "Bob", "Charlie", "Diana", "Eve"],
    "Age":        [25, 30, 35, 28, 32],
    "Salary":     [50000, 60000, 75000, 55000, 70000],
    "Department": ["ML", "ML", "Data", "Data", "ML"],
    "Experience": [2, 5, 8, 3, 6],
})
print(df)
print(f"\nShape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")

# ✅ EXERCISE 5.1: Display basic statistics of the DataFrame
stats = None  # 👈 YOUR CODE HERE (hint: df.describe())
# print(f"\nStatistics:\n{stats}")


# ──────────────────────────────────────────────────────
# 6. SELECTING & FILTERING DATA
# ──────────────────────────────────────────────────────
print("\n--- 6. Selecting & Filtering ---")

# Example: Select a column
print(f"Names:\n{df['Name']}\n")

# Example: Filter rows
ml_team = df[df["Department"] == "ML"]
print(f"ML Team:\n{ml_team}\n")

# ✅ EXERCISE 6.1: Select employees with salary > 55000
high_earners = None  # 👈 YOUR CODE HERE
# print(f"High earners:\n{high_earners}")

# ✅ EXERCISE 6.2: Select Name and Salary columns only
name_salary = None  # 👈 YOUR CODE HERE (hint: df[["col1", "col2"]])
# print(f"Name & Salary:\n{name_salary}")

# ✅ EXERCISE 6.3: Find ML team members with > 3 years experience
senior_ml = None  # 👈 YOUR CODE HERE (use & for AND condition)
# print(f"Senior ML:\n{senior_ml}")


# ──────────────────────────────────────────────────────
# 7. GROUPBY & AGGREGATION (Core data analysis skill)
# ──────────────────────────────────────────────────────
print("\n--- 7. GroupBy & Aggregation ---")

# Example: Average salary by department
avg_by_dept = df.groupby("Department")["Salary"].mean()
print(f"Avg salary by dept:\n{avg_by_dept}\n")

# ✅ EXERCISE 7.1: Find the max experience in each department
max_exp = None  # 👈 YOUR CODE HERE
# print(f"Max experience by dept:\n{max_exp}")

# ✅ EXERCISE 7.2: Count employees in each department
dept_counts = None  # 👈 YOUR CODE HERE (hint: value_counts() or groupby + count)
# print(f"Dept counts:\n{dept_counts}")

# ✅ EXERCISE 7.3: Get multiple stats per department (mean salary AND mean experience)
dept_stats = None  # 👈 YOUR CODE HERE (hint: groupby + agg)
# print(f"Dept stats:\n{dept_stats}")


# ──────────────────────────────────────────────────────
# 8. ADDING & MODIFYING COLUMNS
# ──────────────────────────────────────────────────────
print("\n--- 8. Adding & Modifying Columns ---")

# Example: Add a column
df["Salary_K"] = df["Salary"] / 1000
print(f"With Salary_K:\n{df}\n")

# ✅ EXERCISE 8.1: Add a "Seniority" column: "Senior" if Experience > 4, else "Junior"
# 👈 YOUR CODE HERE (hint: np.where or apply)
# print(f"With Seniority:\n{df}")

# ✅ EXERCISE 8.2: Add a "Salary_per_Year_Exp" column
# 👈 YOUR CODE HERE
# print(f"Salary per year of experience:\n{df[['Name', 'Salary_per_Year_Exp']]}")


# ──────────────────────────────────────────────────────
# 9. HANDLING MISSING DATA (Very common in real ML)
# ──────────────────────────────────────────────────────
print("\n--- 9. Handling Missing Data ---")

messy_df = pd.DataFrame({
    "Feature_A": [1.0, 2.0, np.nan, 4.0, 5.0],
    "Feature_B": [np.nan, 2.0, 3.0, np.nan, 5.0],
    "Label":     ["cat", "dog", "cat", "dog", "cat"],
})
print(f"Messy data:\n{messy_df}\n")
print(f"Missing values:\n{messy_df.isnull().sum()}\n")

# ✅ EXERCISE 9.1: Fill missing values in Feature_A with the column mean
filled_a = None  # 👈 YOUR CODE HERE (hint: fillna)
# print(f"Filled Feature_A: {filled_a.tolist()}")

# ✅ EXERCISE 9.2: Drop rows that have any missing values
clean_df = None  # 👈 YOUR CODE HERE (hint: dropna)
# print(f"Clean data:\n{clean_df}")


# ──────────────────────────────────────────────────────
# 🎉 SOLUTIONS
# ──────────────────────────────────────────────────────
"""
SOLUTIONS — Try everything above before looking!

1.1: zeros = np.zeros((4, 3))
1.2: identity = np.eye(3)
1.3: linspace_arr = np.linspace(0, 1, 10)

2.1: distance = np.sqrt(np.sum((point1 - point2) ** 2))
2.2: standardized = (data - data.mean()) / data.std()

3.1: last_two = dataset[-2:]
3.2: first_two_features = dataset[:, :2]
3.3: big_samples = dataset[dataset[:, 0] > 5.5]

4.1: dot_product = np.dot(v1, v2)  # or v1 @ v2
4.2: random_data = np.random.randn(100, 5)

5.1: stats = df.describe()

6.1: high_earners = df[df["Salary"] > 55000]
6.2: name_salary = df[["Name", "Salary"]]
6.3: senior_ml = df[(df["Department"] == "ML") & (df["Experience"] > 3)]

7.1: max_exp = df.groupby("Department")["Experience"].max()
7.2: dept_counts = df["Department"].value_counts()
7.3: dept_stats = df.groupby("Department")[["Salary", "Experience"]].mean()

8.1: df["Seniority"] = np.where(df["Experience"] > 4, "Senior", "Junior")
8.2: df["Salary_per_Year_Exp"] = df["Salary"] / df["Experience"]

9.1: filled_a = messy_df["Feature_A"].fillna(messy_df["Feature_A"].mean())
9.2: clean_df = messy_df.dropna()
"""

print("\n✅ File ran successfully! Complete the exercises above.")
