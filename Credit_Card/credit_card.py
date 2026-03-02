# # # ==============================
# # # Credit Card Fraud Detection
# # # Dataset & Preprocessing
# # # ==============================

# # # Import libraries
# # import pandas as pd
# # import numpy as np

# # from sklearn.model_selection import train_test_split
# # from sklearn.preprocessing import StandardScaler
# # from imblearn.over_sampling import SMOTE

# # # 1. Load Dataset
# # # Download from:
# # # https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# # df = pd.read_csv("creditcard.csv")

# # # 2. Initial Data Inspection
# # print("Dataset Shape:", df.shape)
# # print("\nFirst 5 Rows:\n", df.head())
# # print("\nClass Distribution:\n", df['Class'].value_counts())

# # # 3. Check Missing Values
# # print("\nMissing Values:\n", df.isnull().sum())

# # # 4. Feature Scaling
# # scaler = StandardScaler()
# # df['Amount'] = scaler.fit_transform(df[['Amount']])
# # df['Time'] = scaler.fit_transform(df[['Time']])

# # # 5. Define Features and Target
# # X = df.drop('Class', axis=1)
# # y = df['Class']

# # # 6. Stratified Splitting (70% Train, 15% Val, 15% Test)

# # # First split: Train (70%) and Temp (30%)
# # X_train, X_temp, y_train, y_temp = train_test_split(
# #     X, y,
# #     test_size=0.30,
# #     stratify=y,
# #     random_state=42
# # )

# # # Second split: Validation (15%) and Test (15%)
# # X_val, X_test, y_val, y_test = train_test_split(
# #     X_temp, y_temp,
# #     test_size=0.50,
# #     stratify=y_temp,
# #     random_state=42
# # )

# # print("\nTrain Set Shape:", X_train.shape)
# # print("Validation Set Shape:", X_val.shape)
# # print("Test Set Shape:", X_test.shape)

# # # 7. Apply SMOTE ONLY on Training Data
# # smote = SMOTE(random_state=42)

# # X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# # print("\nAfter SMOTE - Training Set Class Distribution:")
# # print(pd.Series(y_train_smote).value_counts())

# # # Import necessary libraries
# # import pandas as pd
# # from sklearn.model_selection import train_test_split
# # from sklearn.preprocessing import MinMaxScaler
# # from imblearn.over_sampling import SMOTE

# # # Load the dataset
# # data = pd.read_csv("creditcard.csv")  # Replace with your local path

# # # Initial data inspection
# # print("First 5 Rows:")
# # print(data.head())
# # print("\nClass Distribution:")
# # print(data['Class'].value_counts())
# # print("\nMissing Values:")
# # print(data.isnull().sum())

# # # Separate features and target
# # X = data.drop('Class', axis=1)
# # y = data['Class']

# # # Normalize 'Time' and 'Amount' features
# # scaler = MinMaxScaler()
# # X[['Time','Amount']] = scaler.fit_transform(X[['Time','Amount']])

# # # Split data into train, validation, and test sets (70/15/15) with stratification
# # X_train, X_temp, y_train, y_temp = train_test_split(
# #     X, y, test_size=0.30, random_state=42, stratify=y)

# # X_val, X_test, y_val, y_test = train_test_split(
# #     X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

# # print("\nTrain Set Shape:", X_train.shape)
# # print("Validation Set Shape:", X_val.shape)
# # print("Test Set Shape:", X_test.shape)

# # # Handle class imbalance with SMOTE on training set
# # smote = SMOTE(random_state=42)
# # X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# # print("\nAfter SMOTE - Training Set Class Distribution:")
# # print(y_train_res.value_counts())

# # -------------------------------
# # Credit Card Fraud Detection Preprocessing
# # -------------------------------

# # Import libraries
# import pandas as pd
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# from collections import Counter
# from imblearn.over_sampling import SMOTE

# # -------------------------------
# # 1. Load Dataset
# # -------------------------------
# # Dataset URL (Kaggle): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# df = pd.read_csv("archive/creditcard.csv")  # Replace with your local path to 'creditcard.csv'

# # -------------------------------
# # 2. Initial Data Inspection
# # -------------------------------
# print("First 5 Rows:")
# print(df.head())

# print("\nClass Distribution:")
# print(df['Class'].value_counts())

# print("\nMissing Values:")
# print(df.isnull().sum())

# # -------------------------------
# # 3. Encoding Categorical Features
# # -------------------------------
# # NOTE: This dataset has no categorical features, target variable 'Class' is already binary (0/1)

# # -------------------------------
# # 4. Normalization of Numerical Features
# # -------------------------------
# scaler = MinMaxScaler()
# num_features = ['Time', 'Amount']
# df[num_features] = scaler.fit_transform(df[num_features])

# print("\nFirst 5 Rows After Normalization:")
# print(df.head())

# # -------------------------------
# # 5. Split Dataset
# # -------------------------------
# X = df.drop('Class', axis=1)
# y = df['Class']

# # Split into train (70%), temp (30%)
# X_train, X_temp, y_train, y_temp = train_test_split(
#     X, y, test_size=0.3, stratify=y, random_state=42
# )

# # Split temp into validation (15%) and test (15%)
# X_val, X_test, y_val, y_test = train_test_split(
#     X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
# )

# print("\nTrain Set Shape:", X_train.shape)
# print("Validation Set Shape:", X_val.shape)
# print("Test Set Shape:", X_test.shape)

# # -------------------------------
# # 6. Handling Class Imbalance with SMOTE (for training set only)
# # -------------------------------
# smote = SMOTE(random_state=42)
# X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# print("\nAfter SMOTE - Training Set Class Distribution:")
# print(Counter(y_train_res))

# Credit Card Fraud Detection - Preprocessing

# Credit Card Fraud Detection - Preprocessing

# 1️⃣ Import required libraries
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# 2️⃣ Load dataset
df = pd.read_csv("creditcard.csv")  # replace with your path if needed

# 3️⃣ Initial Data Inspection
print("First 5 Rows:")
print(df.head())
print("\nClass Distribution:")
print(df['Class'].value_counts())
print("\nMissing Values:")
print(df.isnull().sum())

# 4️⃣ Encoding Categorical Features
# For this dataset, all features are numerical except the target 'Class'
# So no encoding is needed here. For other datasets, apply one-hot or label encoding.

# 5️⃣ Normalization of numerical features
scaler = MinMaxScaler()
df[['Time', 'Amount']] = scaler.fit_transform(df[['Time', 'Amount']])

# 6️⃣ Splitting features and target
X = df.drop('Class', axis=1)
y = df['Class']

# 7️⃣ Train, Validation, Test Split (Stratified)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("\nTrain Set Shape:", X_train.shape)
print("Validation Set Shape:", X_val.shape)
print("Test Set Shape:", X_test.shape)

# 8️⃣ Handling Class Imbalance with SMOTE (only on training set)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE - Training Set Class Distribution:")
print(y_train_res.value_counts())
