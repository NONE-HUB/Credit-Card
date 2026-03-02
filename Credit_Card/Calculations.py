# ==============================
# CREDIT CARD FRAUD DETECTION
# Evaluation Metrics Calculation
# ==============================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score

# ------------------------------
# 1. Load Dataset
# ------------------------------
df = pd.read_csv("creditcard.csv")

# ------------------------------
# 2. Features and Target
# ------------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# ------------------------------
# 3. Normalize Amount & Time
# ------------------------------
scaler = StandardScaler()
X[["Amount", "Time"]] = scaler.fit_transform(X[["Amount", "Time"]])

# ------------------------------
# 4. Train-Test Split (Stratified)
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ------------------------------
# 5. Train Logistic Regression
# ------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ------------------------------
# 6. Predictions
# ------------------------------
y_pred = model.predict(X_test)

# ------------------------------
# 7. Confusion Matrix
# ------------------------------
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix")
print(cm)

print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# ------------------------------
# 8. Metric Calculations
# ------------------------------

# False Positive Rate
fpr = fp / (fp + tn)

# True Positive Rate (Recall)
tpr = tp / (tp + fn)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Precision
precision = precision_score(y_test, y_pred)

# Recall
recall = recall_score(y_test, y_pred)

# F1 Score
f1 = f1_score(y_test, y_pred)

print("\nEvaluation Metrics")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)
print("TPR (Recall):", tpr)
print("FPR:", fpr)

# ------------------------------
# 9. Classification Report
# ------------------------------
print("\nClassification Report")
print(classification_report(y_test, y_pred))