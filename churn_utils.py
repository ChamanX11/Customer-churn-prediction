
import pandas as pd
import numpy as np


# Load the customer churn dataset
def load_data():
    file_path = "data/Customer_churn.csv"
    df = pd.read_csv(file_path)
    return df


# Clean and prepare the dataset
def prepare_data(df):
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Clean column names
    df.columns = df.columns.str.strip()

    # Clean text columns
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    # Convert Churn column to numeric
    if "Churn" in df.columns:
        df["Churn"] = pd.to_numeric(
            df["Churn"], errors="coerce"
        )

    return df


# Calculate the percentage of customers who churned
def get_churn_rate(df):
    if "Churn" not in df.columns or len(df) == 0:
        return 0

    return round(df["Churn"].mean() * 100, 2)


# Assign risk levels to customers
def assign_risk(probability):
    if probability >= 0.70:
        return "High Risk"
    elif probability >= 0.40:
        return "Medium Risk"
    else:
        return "Low Risk"


# Get basic dataset information
def get_data_summary(df):
    summary = {
        "total_customers": len(df),
        "total_columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }

    if "Churn" in df.columns:
        summary["churn_rate"] = get_churn_rate(df)
    else:
        summary["churn_rate"] = 0

    return summary
