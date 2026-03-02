# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from imblearn.over_sampling import SMOTE
from collections import Counter


# ===============================
# 2. Load Dataset
# ===============================
df = pd.read_csv("creditcard.csv")   # Make sure file is in same folder

# Features & Target
X = df.drop("Class", axis=1)   # Target column is "Class"
y = df["Class"]

# ===============================
# 3. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# 4. Feature Scaling
# ===============================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ======================================================
# =============== BASELINE MODEL =======================
# ======================================================

print("\n================ BASELINE MODEL ================")

baseline_model = LogisticRegression(
    C=10,
    penalty='l2',
    solver='lbfgs',
    max_iter=1000
)

baseline_model.fit(X_train_scaled, y_train)

y_pred_base = baseline_model.predict(X_test_scaled)
y_prob_base = baseline_model.predict_proba(X_test_scaled)[:, 1]

# Confusion Matrix
cm_base = confusion_matrix(y_test, y_pred_base)
tn, fp, fn, tp = cm_base.ravel()

print("\nConfusion Matrix (Baseline)")
print(cm_base)

# Metrics
accuracy = accuracy_score(y_test, y_pred_base)
precision = precision_score(y_test, y_pred_base)
recall = recall_score(y_test, y_pred_base)
f1 = f1_score(y_test, y_pred_base)
auc = roc_auc_score(y_test, y_prob_base)

fpr_value = fp / (fp + tn)
tpr_value = recall

print("\nEvaluation Metrics (Baseline)")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)
print("TPR (Recall):", tpr_value)
print("FPR:", fpr_value)
print("AUC:", auc)

print("\nClassification Report (Baseline)")
print(classification_report(y_test, y_pred_base))


# ======================================================
# =============== SMOTE MODEL ==========================
# ======================================================

print("\n================ SMOTE MODEL ================")

print("Before SMOTE:", Counter(y_train))

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)

print("After SMOTE:", Counter(y_train_sm))

smote_model = LogisticRegression(
    C=10,
    penalty='l2',
    solver='lbfgs',
    max_iter=1000
)

smote_model.fit(X_train_sm, y_train_sm)

y_pred_sm = smote_model.predict(X_test_scaled)
y_prob_sm = smote_model.predict_proba(X_test_scaled)[:, 1]

# Confusion Matrix
cm_sm = confusion_matrix(y_test, y_pred_sm)
tn_sm, fp_sm, fn_sm, tp_sm = cm_sm.ravel()

print("\nConfusion Matrix (SMOTE)")
print(cm_sm)

# Metrics
accuracy_sm = accuracy_score(y_test, y_pred_sm)
precision_sm = precision_score(y_test, y_pred_sm)
recall_sm = recall_score(y_test, y_pred_sm)
f1_sm = f1_score(y_test, y_pred_sm)
auc_sm = roc_auc_score(y_test, y_prob_sm)

fpr_sm = fp_sm / (fp_sm + tn_sm)
tpr_sm = recall_sm

print("\nEvaluation Metrics (SMOTE)")
print("Accuracy :", accuracy_sm)
print("Precision:", precision_sm)
print("Recall   :", recall_sm)
print("F1-Score :", f1_sm)
print("TPR (Recall):", tpr_sm)
print("FPR:", fpr_sm)
print("AUC:", auc_sm)

print("\nClassification Report (SMOTE)")
print(classification_report(y_test, y_pred_sm))


# ======================================================
# =============== CONFUSION MATRIX PLOT ===============
# ======================================================

plt.figure()
sns.heatmap(cm_sm, annot=True, fmt='d')
plt.title("Confusion Matrix - SMOTE Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()


# ======================================================
# =============== ROC CURVE ============================
# ======================================================

fpr_base, tpr_base, _ = roc_curve(y_test, y_prob_base)
fpr_sm_curve, tpr_sm_curve, _ = roc_curve(y_test, y_prob_sm)

plt.figure()
plt.plot(fpr_base, tpr_base, label="Baseline (AUC = %0.3f)" % auc)
plt.plot(fpr_sm_curve, tpr_sm_curve, label="SMOTE (AUC = %0.3f)" % auc_sm)
plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()