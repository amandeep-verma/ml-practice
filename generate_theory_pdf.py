"""
Generate the ML Concepts & Theory PDF.
Run: python3 generate_theory_pdf.py
"""

from fpdf import FPDF


class MLTheoryPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Machine Learning -- Concepts & Theory", align="R")
        self.ln(4)
        self.set_draw_color(52, 152, 219)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 18)
        self.set_text_color(41, 128, 185)
        self.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(41, 128, 185)
        self.set_line_width(0.8)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(44, 62, 80)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def subsection_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(52, 73, 94)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def key_point(self, text):
        self.set_fill_color(235, 245, 255)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(41, 128, 185)
        x = self.get_x()
        y = self.get_y()
        self.rect(10, y, 190, 8, style="F")
        self.set_xy(12, y)
        self.cell(186, 8, f"Key: {text}")
        self.ln(10)

    def formula(self, label, formula_text):
        self.set_fill_color(245, 245, 245)
        self.set_font("Courier", "", 10)
        self.set_text_color(30, 30, 30)
        y = self.get_y()
        self.rect(15, y, 180, 8, style="F")
        self.set_xy(17, y)
        self.cell(176, 8, f"{label}: {formula_text}")
        self.ln(10)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(50, 50, 50)
        self.cell(5)
        self.cell(5, 5.5, "-")
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def add_separator(self):
        self.ln(4)
        self.set_draw_color(200, 200, 200)
        self.set_line_width(0.3)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)


def build_pdf():
    pdf = MLTheoryPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ─────────── TITLE PAGE ───────────
    pdf.add_page()
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 32)
    pdf.set_text_color(41, 128, 185)
    pdf.cell(0, 15, "Machine Learning", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(44, 62, 80)
    pdf.cell(0, 12, "Concepts & Theory", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_draw_color(41, 128, 185)
    pdf.set_line_width(1)
    pdf.line(60, pdf.get_y(), 150, pdf.get_y())
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, "A Complete Beginner's Guide", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "From Python Basics to Neural Networks", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(40)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 6, "Companion material for the ML Practice repository", align="C", new_x="LMARGIN", new_y="NEXT")

    # ─────────── TABLE OF CONTENTS ───────────
    pdf.add_page()
    pdf.chapter_title("Table of Contents")
    toc = [
        ("1", "What is Machine Learning?"),
        ("2", "Python Essentials for ML"),
        ("3", "NumPy & Pandas"),
        ("4", "Data Visualization & EDA"),
        ("5", "Linear Regression"),
        ("6", "Classification Algorithms"),
        ("7", "Model Evaluation Metrics"),
        ("8", "Data Preprocessing"),
        ("9", "Neural Networks"),
        ("10", "Next Steps & Resources"),
    ]
    for num, title in toc:
        pdf.set_font("Helvetica", "", 12)
        pdf.set_text_color(50, 50, 50)
        pdf.cell(10, 8, num + ".")
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")

    # ─────────── CHAPTER 1: WHAT IS ML? ───────────
    pdf.add_page()
    pdf.chapter_title("1. What is Machine Learning?")

    pdf.body_text(
        "Machine Learning (ML) is a branch of Artificial Intelligence where computers "
        "learn patterns from data without being explicitly programmed. Instead of writing "
        "rules, we feed the computer examples and it discovers the rules itself."
    )

    pdf.section_title("Types of Machine Learning")

    pdf.subsection_title("1.1 Supervised Learning")
    pdf.body_text(
        "The model learns from labeled data (input-output pairs). "
        "Like a student learning with an answer key."
    )
    pdf.bullet("Regression: Predict a continuous value (house price, temperature)")
    pdf.bullet("Classification: Predict a category (spam/not spam, cat/dog)")

    pdf.subsection_title("1.2 Unsupervised Learning")
    pdf.body_text(
        "The model finds hidden patterns in unlabeled data. "
        "Like grouping customers by behavior without predefined labels."
    )
    pdf.bullet("Clustering: Group similar items (K-Means, DBSCAN)")
    pdf.bullet("Dimensionality Reduction: Compress features (PCA, t-SNE)")

    pdf.subsection_title("1.3 Reinforcement Learning")
    pdf.body_text(
        "An agent learns by interacting with an environment and receiving rewards or penalties. "
        "Used in robotics, game AI (AlphaGo), and self-driving cars."
    )

    pdf.section_title("The ML Workflow")
    pdf.body_text(
        "Every ML project follows these steps:\n"
        "1. Define the problem\n"
        "2. Collect and explore data (EDA)\n"
        "3. Preprocess data (clean, encode, scale)\n"
        "4. Split into train/test sets\n"
        "5. Choose and train a model\n"
        "6. Evaluate performance\n"
        "7. Tune hyperparameters\n"
        "8. Deploy the model"
    )

    pdf.key_point(
        "ML is about finding patterns in data. More data + better features = better models."
    )

    # ─────────── CHAPTER 2: PYTHON ESSENTIALS ───────────
    pdf.add_page()
    pdf.chapter_title("2. Python Essentials for ML")

    pdf.body_text(
        "Python is the #1 language for ML because of its simplicity and rich ecosystem. "
        "Here are the key concepts you must know:"
    )

    pdf.section_title("Key Concepts")

    pdf.subsection_title("List Comprehensions")
    pdf.body_text(
        "A concise way to create lists. Used constantly in data processing. "
        "Syntax: [expression for item in iterable if condition]"
    )
    pdf.formula("Example", "[x**2 for x in range(10) if x > 3]")

    pdf.subsection_title("Dictionaries")
    pdf.body_text(
        "Key-value stores. Perfect for mapping features to values, storing model configs, "
        "and counting occurrences. Dict comprehensions work like list comprehensions."
    )

    pdf.subsection_title("Functions & Lambda")
    pdf.body_text(
        "Write reusable functions for data transformations. Lambda functions are anonymous "
        "one-liners, often used with map(), filter(), and sorted()."
    )
    pdf.formula("Lambda", "sorted(data, key=lambda x: x['score'], reverse=True)")

    pdf.subsection_title("Classes (OOP)")
    pdf.body_text(
        "ML frameworks (PyTorch, TensorFlow) use classes extensively. A neural network "
        "is typically defined as a class with __init__() and forward() methods."
    )

    pdf.key_point(
        "Master list/dict comprehensions and lambda -- you'll use them in every ML project."
    )

    # ─────────── CHAPTER 3: NUMPY & PANDAS ───────────
    pdf.add_page()
    pdf.chapter_title("3. NumPy & Pandas")

    pdf.section_title("NumPy -- Numerical Computing")
    pdf.body_text(
        "NumPy is the foundation of all ML in Python. It provides fast, vectorized operations "
        "on arrays (no Python loops needed). Key ideas:"
    )
    pdf.bullet("ndarray: The core data structure. Think of it as a matrix of numbers.")
    pdf.bullet("Vectorization: Operations apply element-wise automatically (a + b adds each pair).")
    pdf.bullet("Broadcasting: NumPy automatically aligns arrays of different shapes.")
    pdf.bullet("Linear Algebra: Dot products, matrix multiplication, eigenvalues -- all built in.")

    pdf.subsection_title("Essential Operations")
    pdf.formula("Create", "np.zeros((3,4)), np.ones((2,2)), np.random.randn(100,5)")
    pdf.formula("Stats", "arr.mean(), arr.std(), arr.min(), arr.max(), arr.argmax()")
    pdf.formula("Reshape", "arr.reshape(10, -1), arr.flatten(), arr.T")
    pdf.formula("Linear Alg", "np.dot(a, b), a @ b, np.linalg.norm(a)")

    pdf.add_separator()

    pdf.section_title("Pandas -- Data Analysis")
    pdf.body_text(
        "Pandas provides the DataFrame -- a table with labeled rows and columns. "
        "It's how you load, explore, and clean datasets before feeding them to ML models."
    )
    pdf.bullet("DataFrame: 2D table (like Excel). Each column can have a different type.")
    pdf.bullet("Series: A single column. Supports vectorized operations like NumPy.")
    pdf.bullet("GroupBy: Split data by categories, apply aggregations (mean, sum, count).")
    pdf.bullet("Handling NaN: fillna(), dropna(), isna() for missing data.")

    pdf.subsection_title("Common Workflow")
    pdf.body_text(
        "1. Load data: df = pd.read_csv('data.csv')\n"
        "2. Explore: df.head(), df.describe(), df.info()\n"
        "3. Clean: df.dropna(), df.fillna(), df.drop_duplicates()\n"
        "4. Transform: df.groupby(), df.apply(), pd.get_dummies()\n"
        "5. Extract: X = df[features].values, y = df[target].values"
    )

    pdf.key_point(
        "NumPy for math, Pandas for data. Together they handle 90% of data work."
    )

    # ─────────── CHAPTER 4: VISUALIZATION ───────────
    pdf.add_page()
    pdf.chapter_title("4. Data Visualization & EDA")

    pdf.body_text(
        "Exploratory Data Analysis (EDA) is the first thing you do with any dataset. "
        "Visualizations reveal patterns, outliers, and distributions that inform model choices."
    )

    pdf.section_title("Essential Plot Types")

    pdf.subsection_title("Scatter Plot")
    pdf.body_text(
        "Shows relationship between two continuous variables. "
        "Reveals correlations, clusters, and outliers. "
        "Use when: comparing feature pairs, visualizing classification boundaries."
    )

    pdf.subsection_title("Histogram")
    pdf.body_text(
        "Shows the distribution of a single variable. "
        "Reveals if data is normal, skewed, bimodal, or has outliers. "
        "Use when: checking if features are normally distributed (many models assume this)."
    )

    pdf.subsection_title("Box Plot")
    pdf.body_text(
        "Shows median, quartiles, and outliers. "
        "The box spans Q1 to Q3, whiskers extend to 1.5*IQR. Points beyond are outliers. "
        "Use when: comparing distributions across categories, detecting outliers."
    )

    pdf.subsection_title("Correlation Heatmap")
    pdf.body_text(
        "A colored grid showing correlations between all feature pairs. "
        "Values range from -1 (perfect inverse) to +1 (perfect positive). "
        "Use when: identifying redundant features (highly correlated) or useful predictors."
    )

    pdf.subsection_title("Training Curve")
    pdf.body_text(
        "Plots loss (or accuracy) over training epochs. "
        "If training loss decreases but validation loss increases, the model is overfitting. "
        "Use when: monitoring model training, diagnosing under/overfitting."
    )

    pdf.key_point(
        "Always visualize before modeling. EDA prevents wasted time on bad data."
    )

    # ─────────── CHAPTER 5: LINEAR REGRESSION ───────────
    pdf.add_page()
    pdf.chapter_title("5. Linear Regression")

    pdf.body_text(
        "Linear Regression is the simplest ML algorithm. It fits a straight line "
        "through data to predict a continuous value."
    )

    pdf.section_title("The Math")
    pdf.formula("Equation", "y = w * x + b  (w=weight/slope, b=bias/intercept)")
    pdf.formula("Goal", "Find w and b that minimize the error between predictions and actual values")
    pdf.formula("Loss (MSE)", "MSE = (1/n) * sum((y_actual - y_predicted)^2)")

    pdf.section_title("How It Learns")
    pdf.body_text(
        "Two methods to find optimal w and b:\n\n"
        "1. Normal Equation (closed-form): Calculates the exact solution using linear algebra. "
        "Fast for small datasets. Formula: w = (X^T X)^(-1) X^T y\n\n"
        "2. Gradient Descent (iterative): Starts with random w,b, calculates the gradient "
        "(direction of steepest error increase), then moves in the opposite direction. "
        "Repeats until convergence. This is how neural networks learn too."
    )

    pdf.section_title("Key Concepts")
    pdf.bullet("R-squared (R2): How much variance is explained. R2=1 is perfect, R2=0 means model is useless.")
    pdf.bullet("Underfitting: Model is too simple (straight line for curved data). Fix: add polynomial features.")
    pdf.bullet("Overfitting: Model memorizes training data. Fix: regularization (Ridge, Lasso), more data.")
    pdf.bullet("Regularization: Penalizes large weights. L1 (Lasso) makes some weights zero. L2 (Ridge) shrinks them.")

    pdf.formula("Ridge (L2)", "Loss = MSE + alpha * sum(w^2)")
    pdf.formula("Lasso (L1)", "Loss = MSE + alpha * sum(|w|)")

    pdf.key_point("Linear Regression is interpretable -- you can see exactly how each feature affects the prediction.")

    # ─────────── CHAPTER 6: CLASSIFICATION ───────────
    pdf.add_page()
    pdf.chapter_title("6. Classification Algorithms")

    pdf.body_text(
        "Classification predicts a category (discrete label) instead of a continuous value. "
        "Here are the four most important algorithms for beginners:"
    )

    pdf.section_title("Logistic Regression")
    pdf.body_text(
        "Despite the name, it's for classification. Uses the sigmoid function to output "
        "a probability between 0 and 1. Decision boundary: predict class 1 if P > 0.5."
    )
    pdf.formula("Sigmoid", "P(y=1) = 1 / (1 + e^(-z)),  where z = w*x + b")
    pdf.bullet("Pros: Fast, interpretable, good baseline. Works well for linearly separable data.")
    pdf.bullet("Cons: Can't capture complex non-linear boundaries.")

    pdf.section_title("Decision Trees")
    pdf.body_text(
        "Splits data based on feature thresholds to create a tree of decisions. "
        "At each node, picks the split that best separates the classes."
    )
    pdf.bullet("Splitting Criteria: Gini impurity or Information Gain (entropy).")
    pdf.bullet("Pros: Intuitive, no scaling needed, handles mixed data types.")
    pdf.bullet("Cons: Prone to overfitting. Fix: limit max_depth, min_samples_leaf.")

    pdf.section_title("Random Forest")
    pdf.body_text(
        "An ensemble of many decision trees. Each tree is trained on a random subset "
        "of data and features. Final prediction = majority vote."
    )
    pdf.bullet("Bagging: Training each tree on a random bootstrap sample.")
    pdf.bullet("Feature Randomness: Each split considers only a subset of features.")
    pdf.bullet("Pros: More accurate, resistant to overfitting, gives feature importance scores.")
    pdf.bullet("Key Hyperparameter: n_estimators (number of trees). More is usually better.")

    pdf.section_title("K-Nearest Neighbors (KNN)")
    pdf.body_text(
        "No training phase. For each new point, find the K closest training points "
        "and predict the majority class."
    )
    pdf.bullet("Distance Metric: Usually Euclidean. Feature scaling is critical!")
    pdf.bullet("Small K: More complex boundary, risk of overfitting. Large K: Smoother, simpler.")
    pdf.bullet("Pros: Simple, no assumptions. Cons: Slow on large datasets (must compute all distances).")

    pdf.key_point("Start with Logistic Regression as baseline, then try Random Forest for better accuracy.")

    # ─────────── CHAPTER 7: EVALUATION METRICS ───────────
    pdf.add_page()
    pdf.chapter_title("7. Model Evaluation Metrics")

    pdf.section_title("Regression Metrics")
    pdf.formula("MSE", "Mean Squared Error = (1/n) * sum((y - y_hat)^2)")
    pdf.formula("RMSE", "Root MSE = sqrt(MSE)  -- same units as target")
    pdf.formula("MAE", "Mean Absolute Error = (1/n) * sum(|y - y_hat|)")
    pdf.formula("R2", "R-squared = 1 - (sum((y - y_hat)^2) / sum((y - y_mean)^2))")

    pdf.section_title("Classification Metrics")

    pdf.subsection_title("Confusion Matrix")
    pdf.body_text(
        "A 2x2 table for binary classification:\n"
        "  - True Positives (TP): Correctly predicted positive\n"
        "  - True Negatives (TN): Correctly predicted negative\n"
        "  - False Positives (FP): Predicted positive, was negative (Type I error)\n"
        "  - False Negatives (FN): Predicted negative, was positive (Type II error)"
    )

    pdf.formula("Accuracy", "(TP + TN) / (TP + TN + FP + FN)")
    pdf.formula("Precision", "TP / (TP + FP)  -- Of predicted positives, how many correct?")
    pdf.formula("Recall", "TP / (TP + FN)  -- Of actual positives, how many caught?")
    pdf.formula("F1 Score", "2 * (Precision * Recall) / (Precision + Recall)")

    pdf.subsection_title("When to Use What")
    pdf.bullet("Accuracy: Good when classes are balanced. Misleading when imbalanced (99% negative).")
    pdf.bullet("Precision: Important when false positives are costly (spam filter, legal).")
    pdf.bullet("Recall: Important when false negatives are costly (disease detection, fraud).")
    pdf.bullet("F1: Best single metric when you need to balance precision and recall.")

    pdf.section_title("Cross-Validation")
    pdf.body_text(
        "K-Fold CV splits data into K parts. Train on K-1 parts, test on the remaining 1. "
        "Repeat K times. Reports mean +/- std of the metric. "
        "Much more reliable than a single train/test split."
    )

    pdf.key_point("Never evaluate on training data. Always use a held-out test set or cross-validation.")

    # ─────────── CHAPTER 8: PREPROCESSING ───────────
    pdf.add_page()
    pdf.chapter_title("8. Data Preprocessing")

    pdf.body_text(
        "Raw data is almost never ready for ML. Preprocessing transforms messy data "
        "into clean, model-ready features. This step often matters more than model choice."
    )

    pdf.section_title("Handling Missing Data")
    pdf.bullet("Drop rows: Simple but loses data. Only if very few rows are affected (<5%).")
    pdf.bullet("Mean/Median imputation: Replace NaN with column mean (sensitive to outliers) or median.")
    pdf.bullet("Mode imputation: For categorical data, fill with the most frequent value.")
    pdf.bullet("Model-based: Use KNN or regression to predict missing values from other features.")

    pdf.section_title("Encoding Categorical Variables")
    pdf.bullet("Label Encoding: Assigns integers (0, 1, 2...). Only for ordinal data (Low/Medium/High).")
    pdf.bullet("One-Hot Encoding: Creates binary columns. For nominal data (Red/Blue/Green).")
    pdf.bullet("Target Encoding: Replace category with mean of target. Risk of data leakage.")

    pdf.section_title("Feature Scaling")
    pdf.formula("StandardScaler", "(x - mean) / std  -->  mean=0, std=1")
    pdf.formula("MinMaxScaler", "(x - min) / (max - min)  -->  range [0, 1]")
    pdf.bullet("Required for: KNN, SVM, Neural Networks, PCA (distance/gradient based).")
    pdf.bullet("Not required for: Decision Trees, Random Forest (split-based, scale invariant).")

    pdf.section_title("Feature Engineering")
    pdf.body_text(
        "Creating new features from existing ones can dramatically improve models:\n"
        "  - Interaction features: size * bedrooms\n"
        "  - Polynomial features: size^2, size^3\n"
        "  - Ratio features: salary / years_experience\n"
        "  - Binning: Convert age into age_group (young/middle/senior)\n"
        "  - Date features: Extract day_of_week, month, is_weekend"
    )

    pdf.section_title("Sklearn Pipelines")
    pdf.body_text(
        "Pipelines chain preprocessing steps and the model into one object. Benefits:\n"
        "  - Prevents data leakage (scaler fits only on training data)\n"
        "  - Cleaner code (one .fit() and .predict() call)\n"
        "  - Easy to deploy (save entire pipeline as one file)"
    )

    pdf.key_point("Feature engineering is the highest-ROI skill in ML. Great features > complex models.")

    # ─────────── CHAPTER 9: NEURAL NETWORKS ───────────
    pdf.add_page()
    pdf.chapter_title("9. Neural Networks")

    pdf.body_text(
        "Neural networks are the foundation of deep learning. They can learn "
        "complex, non-linear patterns that simpler models cannot."
    )

    pdf.section_title("Architecture")
    pdf.body_text(
        "A neural network has layers of 'neurons' connected by weights:\n"
        "  - Input Layer: Receives the features (one neuron per feature)\n"
        "  - Hidden Layers: Transform inputs through learned weights\n"
        "  - Output Layer: Produces the prediction"
    )

    pdf.section_title("Key Concepts")

    pdf.subsection_title("Activation Functions")
    pdf.body_text(
        "Non-linear functions applied after each layer. Without them, "
        "stacking layers would just be another linear model."
    )
    pdf.formula("ReLU", "f(x) = max(0, x)  -- Most popular for hidden layers")
    pdf.formula("Sigmoid", "f(x) = 1 / (1 + e^(-x))  -- Output layer, binary classification")
    pdf.formula("Softmax", "f(x_i) = e^(x_i) / sum(e^(x_j))  -- Output, multi-class")

    pdf.subsection_title("Forward Pass")
    pdf.body_text(
        "Data flows through the network: input -> multiply by weights -> add bias "
        "-> apply activation -> repeat for each layer -> output prediction."
    )

    pdf.subsection_title("Loss Functions")
    pdf.formula("Binary Cross-Entropy", "-[y*log(p) + (1-y)*log(1-p)]  -- binary classification")
    pdf.formula("Categorical Cross-Entropy", "-sum(y_i * log(p_i))  -- multi-class")
    pdf.formula("MSE", "(1/n)*sum((y - y_hat)^2)  -- regression")

    pdf.subsection_title("Backpropagation")
    pdf.body_text(
        "The algorithm that trains neural networks. Uses the chain rule of calculus "
        "to compute how much each weight contributed to the error, then adjusts "
        "weights in the direction that reduces the loss."
    )

    pdf.subsection_title("Gradient Descent")
    pdf.formula("Update Rule", "w = w - learning_rate * gradient")
    pdf.bullet("Learning Rate: Too high = oscillate. Too low = slow convergence.")
    pdf.bullet("Batch GD: Uses all data. Stochastic GD (SGD): Uses one sample. Mini-batch: Uses a subset.")
    pdf.bullet("Adam Optimizer: Adaptive learning rate. Best default choice.")

    pdf.section_title("Common Problems")
    pdf.bullet("Overfitting: Model memorizes training data. Fix: dropout, regularization, more data.")
    pdf.bullet("Vanishing Gradients: Gradients become tiny in deep networks. Fix: ReLU, skip connections.")
    pdf.bullet("Underfitting: Model too simple. Fix: more layers/neurons, train longer.")

    pdf.key_point(
        "Understand the from-scratch version first, then use PyTorch/TensorFlow for real projects."
    )

    # ─────────── CHAPTER 10: NEXT STEPS ───────────
    pdf.add_page()
    pdf.chapter_title("10. Next Steps & Resources")

    pdf.section_title("After This Course")
    pdf.bullet("Convolutional Neural Networks (CNNs): For image classification and computer vision.")
    pdf.bullet("Recurrent Neural Networks (RNNs/LSTMs): For sequences (text, time series).")
    pdf.bullet("Transformers & Attention: The architecture behind GPT, BERT, and modern NLP.")
    pdf.bullet("Transfer Learning: Fine-tune pre-trained models (saves weeks of training).")
    pdf.bullet("MLOps: Track experiments (MLflow), version models, deploy to production.")

    pdf.section_title("Recommended Free Resources")
    pdf.bullet("Andrew Ng's ML Specialization (Coursera) - Gold standard for theory")
    pdf.bullet("Fast.ai Practical Deep Learning - Best for hands-on coding")
    pdf.bullet("3Blue1Brown YouTube - Visual explanations of math concepts")
    pdf.bullet("StatQuest YouTube - Statistics & ML algorithms explained simply")
    pdf.bullet("Kaggle Learn - Short, focused courses with competitions")

    pdf.section_title("Recommended Books")
    pdf.bullet("Hands-On ML with Scikit-Learn, Keras & TensorFlow (Aurelien Geron)")
    pdf.bullet("An Introduction to Statistical Learning (free PDF)")
    pdf.bullet("Deep Learning with Python (Francois Chollet)")

    pdf.section_title("Practice Strategy")
    pdf.body_text(
        "1. Complete all exercises in the practice files (01-07)\n"
        "2. Join 2-3 Kaggle competitions (even finishing is valuable)\n"
        "3. Build 3 portfolio projects and push to GitHub\n"
        "4. Write blog posts explaining what you learned\n"
        "5. Deploy at least one model as a web app"
    )

    pdf.key_point("Consistency beats intensity. 1 hour daily > 10 hours once a week.")

    # ─────────── SAVE ───────────
    output_path = "ML_Concepts_and_Theory.pdf"
    pdf.output(output_path)
    print(f"PDF generated: {output_path}")
    return output_path


if __name__ == "__main__":
    build_pdf()
