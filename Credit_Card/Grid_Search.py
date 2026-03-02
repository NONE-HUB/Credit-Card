import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

# Step 1: Load the dataset
df = pd.read_csv("creditcard.csv")

# Step 2: Separate features and target
X = df.drop('Class', axis=1)  # all columns except 'Class'
y = df['Class']               # target

# Step 3: Normalize numeric features (all columns are numeric here)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Split into train, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# Step 5: Create pipeline for SMOTE + Logistic Regression
pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('logreg', LogisticRegression(max_iter=1000, random_state=42))
])

# Step 6: Define hyper-parameter grid
param_grid = {
    'logreg__C': [0.01, 0.1, 1, 10],
    'logreg__solver': ['lbfgs', 'liblinear'],
    'logreg__penalty': ['l2']
}

# Step 7: GridSearchCV
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring='f1',
    cv=5,
    n_jobs=-1
)

# Step 8: Fit model
grid_search.fit(X_train, y_train)

# Step 9: Print results
print("Best parameters:", grid_search.best_params_)
print("Best F1-score:", grid_search.best_score_)