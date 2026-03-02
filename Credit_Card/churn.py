# ================================
# CHURN PREDICTION - FULL SCRIPT
# Tuned Logistic Regression
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------
# Replace with your dataset path
df = pd.read_csv("creditcard.csv")

# --------------------------------
# 2. DEFINE FEATURES & TARGET
# --------------------------------
# Replace 'Churn' with your actual target column
X = df.drop("Class", axis=1)
y = df["Class"]

# If categorical features exist, encode them
X = pd.get_dummies(X, drop_first=True)

# --------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------
# 4. PIPELINE + HYPERPARAMETER TUNING
# --------------------------------
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=1000))
])

param_grid = {
    'logreg__C': [0.001, 0.01, 0.1, 1, 10],
    'logreg__penalty': ['l2'],
    'logreg__solver': ['lbfgs']
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validated F1:", grid_search.best_score_)

# --------------------------------
# 5. PREDICTIONS
# --------------------------------
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# --------------------------------
# 6. METRICS
# --------------------------------
confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nEvaluation Metrics (Test Set)")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)
print(y_test,X_test)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# --------------------------------
# 7. CONFUSION MATRIX PLOT
# --------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Tuned Logistic Regression")
plt.show()

# --------------------------------
# 8. ROC CURVE
# --------------------------------
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (AUC = {roc_auc:.3f})")
plt.show()

print("AUC Score:", roc_auc)

# --------------------------------
# 9. FEATURE COEFFICIENT PLOT
# --------------------------------
coefficients = best_model.named_steps['logreg'].coef_[0]

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": coefficients
}).sort_values(by="Coefficient")

plt.figure(figsize=(8, 10))
plt.barh(coef_df["Feature"], coef_df["Coefficient"])
plt.xlabel("Coefficient Value")
plt.title("Feature Importance - Logistic Regression")
plt.show()