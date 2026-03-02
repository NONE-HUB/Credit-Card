# 1️⃣ Import required libraries
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
# 2️⃣ Load dataset
df = pd.read_csv("creditcard.csv")  # replace with your path if needed

# Initialize scaler
scaler = MinMaxScaler()

# Select numerical columns to normalize
num_features = ['Time', 'Amount']

# Fit and transform the data
df[num_features] = scaler.fit_transform(df[num_features])

# Display first 5 rows after normalization
print("First 5 Rows After Normalization:")
print(df.head())