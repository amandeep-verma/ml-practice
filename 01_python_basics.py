"""
========================================================
  📘 PHASE 1A — PYTHON FUNDAMENTALS FOR ML
========================================================
  Run this file:  python3 01_python_basics.py

  This file covers essential Python concepts you'll use
  every day in machine learning. Complete each exercise
  by replacing the `None` / `pass` with your solution.
========================================================
"""

# ──────────────────────────────────────────────────────
# 1. LISTS & LIST COMPREHENSIONS
# ──────────────────────────────────────────────────────
print("=" * 50)
print("1. LISTS & LIST COMPREHENSIONS")
print("=" * 50)

# Example: Create a list of squares
squares = [x ** 2 for x in range(10)]
print(f"Squares: {squares}")

# ✅ EXERCISE 1.1: Create a list of even numbers from 0 to 20
even_numbers = [x for x in range(0, 21) if x % 2 == 0]
print(f"Even numbers: {even_numbers}")

# ✅ EXERCISE 1.2: Filter — keep only numbers greater than 50
numbers = [12, 45, 67, 23, 89, 34, 91, 56, 78]
big_numbers = [x for x in numbers if x > 50]
print(f"Big numbers: {big_numbers}")

# ✅ EXERCISE 1.3: Create a list of (number, square) tuples for 1-5
number_square_pairs = [(x, x**2) for x in range(1, 6)]
print(f"Pairs: {number_square_pairs}")  # Expected: [(1,1), (2,4), (3,9), (4,16), (5,25)]


# ──────────────────────────────────────────────────────
# 2. DICTIONARIES
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("2. DICTIONARIES")
print("=" * 50)

# Example: Student grades
grades = {"Alice": 90, "Bob": 85, "Charlie": 92, "Diana": 78}
print(f"Alice's grade: {grades['Alice']}")

# ✅ EXERCISE 2.1: Find the student with the highest grade
top_student = max(grades, key=grades.get)
print(f"Top student: {top_student}")

# ✅ EXERCISE 2.2: Create a dict of {name: "pass"/"fail"} (pass if grade >= 80)
pass_fail = {name: "pass" if grade >= 80 else "fail" for name, grade in grades.items()}
print(f"Pass/Fail: {pass_fail}")

# ✅ EXERCISE 2.3: Count how many students passed
num_passed = sum(1 for v in pass_fail.values() if v == "pass")
print(f"Number passed: {num_passed}")


# ──────────────────────────────────────────────────────
# 3. FUNCTIONS
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("3. FUNCTIONS")
print("=" * 50)


# Example
def celsius_to_fahrenheit(c):
    """Convert Celsius to Fahrenheit"""
    return (c * 9 / 5) + 32


print(f"100°C = {celsius_to_fahrenheit(100)}°F")


# ✅ EXERCISE 3.1: Write a function that returns the mean of a list
def mean(numbers):
    """Calculate the arithmetic mean of a list of numbers"""
    return sum(numbers) / len(numbers)


print(f"Mean of [10, 20, 30]: {mean([10, 20, 30])}")  # Expected: 20.0


# ✅ EXERCISE 3.2: Write a function that returns the standard deviation
def std_dev(numbers):
    """Calculate the standard deviation of a list of numbers
    Formula: sqrt(sum((x - mean)^2) / n)
    """
    m = mean(numbers)
    return (sum((x - m) ** 2 for x in numbers) / len(numbers)) ** 0.5


print(f"Std dev of [2, 4, 4, 4, 5, 5, 7, 9]: {std_dev([2, 4, 4, 4, 5, 5, 7, 9])}")
# Expected: 2.0


# ✅ EXERCISE 3.3: Write a function that normalizes a list (scale to 0-1 range)
def normalize(numbers):
    """Normalize values to [0, 1] range
    Formula: (x - min) / (max - min)
    """
    mn, mx = min(numbers), max(numbers)
    return [(x - mn) / (mx - mn) for x in numbers]


print(f"Normalize [1,2,3,4,5]: {normalize([1, 2, 3, 4, 5])}")
# Expected: [0.0, 0.25, 0.5, 0.75, 1.0]


# ──────────────────────────────────────────────────────
# 4. CLASSES (used heavily in ML frameworks)
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("4. CLASSES")
print("=" * 50)


# Example: A simple data point class
class DataPoint:
    def __init__(self, features, label):
        self.features = features
        self.label = label

    def __repr__(self):
        return f"DataPoint(features={self.features}, label={self.label})"


point = DataPoint([1.5, 2.3, 0.7], "cat")
print(f"Data point: {point}")


# ✅ EXERCISE 4.1: Complete this Dataset class
class Dataset:
    """A simple dataset container, similar to what ML frameworks use"""

    def __init__(self):
        self.data = []
        self.labels = []

    def add(self, features, label):
        """Add a data point to the dataset"""
        self.data.append(features)
        self.labels.append(label)

    def size(self):
        """Return the number of data points"""
        return len(self.data)

    def get_label_counts(self):
        """Return a dict of {label: count}
        Example: {"cat": 3, "dog": 2}
        """
        return {l: self.labels.count(l) for l in set(self.labels)}


ds = Dataset()
ds.add([1, 2], "cat")
ds.add([3, 4], "dog")
ds.add([5, 6], "cat")
print(f"Dataset size: {ds.size()}")           # Expected: 3
print(f"Label counts: {ds.get_label_counts()}")  # Expected: {'cat': 2, 'dog': 1}


# ──────────────────────────────────────────────────────
# 5. LAMBDA & HIGHER-ORDER FUNCTIONS
# ──────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("5. LAMBDA & HIGHER-ORDER FUNCTIONS")
print("=" * 50)

# Example: Sort by second element
pairs = [(1, 3), (4, 1), (2, 5), (3, 2)]
sorted_pairs = sorted(pairs, key=lambda x: x[1])
print(f"Sorted by 2nd element: {sorted_pairs}")

# ✅ EXERCISE 5.1: Sort the list of dicts by 'accuracy' (highest first)
models = [
    {"name": "Linear Regression", "accuracy": 0.75},
    {"name": "Random Forest", "accuracy": 0.92},
    {"name": "SVM", "accuracy": 0.88},
    {"name": "KNN", "accuracy": 0.81},
]
sorted_models = sorted(models, key=lambda m: m['accuracy'], reverse=True)
print("Models ranked by accuracy:")
for m in sorted_models:
    print(f"  {m['name']}: {m['accuracy']:.0%}")

# ✅ EXERCISE 5.2: Use map() to convert all accuracies to percentages
percentages = map(lambda m: m['accuracy'] * 100, models)
print(f"Percentages: {list(percentages)}")  # Expected: [75.0, 92.0, 88.0, 81.0]

# ✅ EXERCISE 5.3: Use filter() to keep only models with accuracy > 85%
good_models = list(filter(lambda m: m['accuracy'] > 0.85, models))
print(f"Good models: {[m['name'] for m in good_models]}")


# ──────────────────────────────────────────────────────
# 🎉 SOLUTIONS (scroll down only after trying!)
# ──────────────────────────────────────────────────────
"""
SOLUTIONS — Try everything above before looking!

1.1: even_numbers = [x for x in range(0, 21) if x % 2 == 0]
1.2: big_numbers = [x for x in numbers if x > 50]
1.3: number_square_pairs = [(x, x**2) for x in range(1, 6)]

2.1: top_student = max(grades, key=grades.get)
2.2: pass_fail = {name: "pass" if grade >= 80 else "fail" for name, grade in grades.items()}
2.3: num_passed = sum(1 for v in pass_fail.values() if v == "pass")

3.1: return sum(numbers) / len(numbers)
3.2: m = mean(numbers)
     return (sum((x - m) ** 2 for x in numbers) / len(numbers)) ** 0.5
3.3: mn, mx = min(numbers), max(numbers)
     return [(x - mn) / (mx - mn) for x in numbers]

4.1: add:  self.data.append(features); self.labels.append(label)
     size: return len(self.data)
     get_label_counts: return {l: self.labels.count(l) for l in set(self.labels)}

5.1: sorted_models = sorted(models, key=lambda m: m['accuracy'], reverse=True)
5.2: percentages = map(lambda m: m['accuracy'] * 100, models)
5.3: good_models = list(filter(lambda m: m['accuracy'] > 0.85, models))
"""

print("\n✅ File ran successfully! Complete the exercises above.")
print("Replace 'None' or 'pass' with your code, then uncomment the print statements.")
