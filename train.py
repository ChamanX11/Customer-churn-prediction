
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

from churn_utils import load_data, prepare_data


# Create the models folder if it does not exist
os.makedirs("models", exist_ok=True)


# Load and clean dataset
print("Loading customer churn dataset...")

df = prepare_data(load_data())

# Check required target column
if "Churn" not in df.columns:
    raise ValueError("Dataset must contain a 'Churn' column.")

# Keep only rows with valid churn labels: 0 or 1
df = df[df["Churn"].isin([0, 1])].copy()

if df.empty:
    raise ValueError("No valid Churn values found. Expected 0 and 1.")

# Separate features and target
X = df.drop(columns=["Churn", "CustomerID"], errors="ignore")
y = df["Churn"].astype(int)

if y.nunique() < 2:
    raise ValueError("Churn must contain both classes: 0 and 1.")

# Identify numeric and categorical columns
numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

# Prepare numeric columns
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical columns
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Create the machine learning model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train the model
print("Training Random Forest model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\n========== MODEL RESULTS ==========")
print(f"Training customers: {len(X_train):,}")
print(f"Testing customers: {len(X_test):,}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"ROC-AUC: {auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save model and feature information
model_info = {
    "model": model,
    "features": X.columns.tolist(),
    "numeric_columns": numeric_columns,
    "categorical_columns": categorical_columns,
    "accuracy": accuracy,
    "roc_auc": auc
}

joblib.dump(model_info, "models/churn_model.joblib")

print("\nModel saved successfully!")
print("Location: models/churn_model.joblib")
print("===================================")
