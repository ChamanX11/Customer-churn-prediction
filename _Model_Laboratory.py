
import os
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report
)


from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

st.set_page_config(
    page_title="Model Laboratory",
    page_icon="🤖",
    layout="wide"
)

# Load CSS
if os.path.exists("assets/style.css"):
    with open("assets/style.css", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

st.title("🤖 Model Laboratory")

st.write(
    "Evaluate the performance of the trained "
    "Random Forest classifier."
)

# Check files
if not os.path.exists("data/customer_churn.csv"):
    st.error("Dataset not found.")
    st.stop()

if not os.path.exists("models/churn_model.joblib"):
    st.error("Model not found. Run python train.py")
    st.stop()

# Load data and model
df = pd.read_csv("data/customer_churn.csv")
df.columns = df.columns.str.strip()

info = joblib.load("models/churn_model.joblib")
model = info["model"]

# Prepare data
df["Churn"] = pd.to_numeric(
    df["Churn"], errors="coerce"
)

df = df[df["Churn"].isin([0, 1])].copy()

X = df.drop(
    columns=["Churn", "CustomerID"],
    errors="ignore"
)

y = df["Churn"].astype(int)

# Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Predictions
try:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

except Exception as error:
    st.error(f"Evaluation failed: {error}")
    st.stop()

# Metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)
auc = roc_auc_score(y_test, probabilities)

st.subheader("Performance Metrics")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Accuracy", f"{accuracy:.2%}")
c2.metric("Precision", f"{precision:.2%}")
c3.metric("Recall", f"{recall:.2%}")
c4.metric("F1 Score", f"{f1:.3f}")
c5.metric("ROC-AUC", f"{auc:.4f}")

st.divider()

# Confusion matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Retained", "Actual Churned"],
    columns=["Predicted Retained", "Predicted Churned"]
)

fig = px.imshow(
    cm_df,
    text_auto=True,
    aspect="auto",
    title="Actual vs Predicted"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig, use_container_width=True)

# Probability distribution
st.subheader("Prediction Probability Distribution")

probability_df = pd.DataFrame({
    "Churn Probability": probabilities,
    "Actual Status": y_test.map({
        0: "Retained",
        1: "Churned"
    }).values
})

fig = px.histogram(
    probability_df,
    x="Churn Probability",
    color="Actual Status",
    nbins=30,
    barmode="overlay",
    title="Churn Probability Distribution"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Metrics are calculated using the held-out test split."
)


import plotly.express as px

from churn_utils import load_data, prepare_data

st.set_page_config(page_title="Data Quality", page_icon="🧹", layout="wide")

css = "assets/style.css"
if os.path.exists(css):
    with open(css, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🧹 Data Quality Monitor")
st.write("Inspect missing values, duplicates, and data consistency.")

raw = load_data()
df = raw.copy()
df.columns = df.columns.str.strip()

missing_total = int(df.isnull().sum().sum())
duplicate_total = int(df.duplicated().sum())
rows, columns = df.shape

a, b, c, d = st.columns(4)
a.metric("Rows", f"{rows:,}")
b.metric("Columns", columns)
c.metric("Missing Cells", f"{missing_total:,}")
d.metric("Duplicate Rows", f"{duplicate_total:,}")

st.divider()
st.subheader("Missing Values by Column")

missing_df = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Missing (%)": (df.isnull().mean().values * 100).round(2),
    "Data Type": df.dtypes.astype(str).values
})

fig = px.bar(
    missing_df, x="Column", y="Missing Values",
    title="Missing Values per Column"
)
fig.update_layout(template="plotly_dark", xaxis_tickangle=-35)
st.plotly_chart(fig, use_container_width=True)
st.dataframe(missing_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Numeric Column Statistics")
numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:
    st.dataframe(
        numeric_df.describe().transpose().round(2),
        use_container_width=True
    )
else:
    st.info("No numeric columns found.")

st.divider()
st.subheader("Duplicate Records")

if duplicate_total:
    st.warning(f"Found {duplicate_total:,} duplicate rows.")
    st.dataframe(df[df.duplicated(keep=False)].head(100), use_container_width=True)
else:
    st.success("No duplicate rows found.")

st.divider()
st.subheader("Cleaned Dataset Preview")

clean_df = prepare_data(raw)
st.write(f"Rows after duplicate removal: {len(clean_df):,}")
st.dataframe(clean_df.head(20), use_container_width=True, hide_index=True)

st.download_button(
    "Download Cleaned Dataset",
    clean_df.to_csv(index=False).encode("utf-8"),
    "cleaned_customer_churn.csv",
    "text/csv"
)

