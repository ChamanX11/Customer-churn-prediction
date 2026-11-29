
import os
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

from churn_utils import load_data, prepare_data, assign_risk

st.set_page_config(page_title="Customer Intelligence", page_icon="👥", layout="wide")

css = "assets/style.css"
if os.path.exists(css):
    with open(css, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("👥 Customer Intelligence")
st.write("Find customers who may need retention support.")

df = prepare_data(load_data())
model_path = "models/churn_model.joblib"

if not os.path.exists(model_path):
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

info = joblib.load(model_path)
model = info["model"]
features = info["features"]

df = df[df["Churn"].isin([0, 1])].copy()
missing = [col for col in features if col not in df.columns]

if missing:
    st.error(f"Dataset is missing model columns: {missing}")
    st.stop()

df["Churn Probability"] = model.predict_proba(df[features])[:, 1]
df["Risk Category"] = df["Churn Probability"].apply(assign_risk)

high_risk = int((df["Risk Category"] == "High Risk").sum())
avg_probability = df["Churn Probability"].mean()

a, b, c = st.columns(3)
a.metric("Customers Analysed", f"{len(df):,}")
b.metric("High-Risk Customers", f"{high_risk:,}")
c.metric("Average Predicted Risk", f"{avg_probability:.1%}")

st.divider()
st.sidebar.subheader("Customer Filters")

risk_options = ["High Risk", "Medium Risk", "Low Risk"]
selected_risks = st.sidebar.multiselect(
    "Risk Category", risk_options, default=risk_options
)

filtered = df[df["Risk Category"].isin(selected_risks)].copy()

if "Subscription Type" in filtered.columns:
    subs = sorted(filtered["Subscription Type"].dropna().unique().tolist())
    selected_subs = st.sidebar.multiselect(
        "Subscription Type", subs, default=subs
    )
    filtered = filtered[filtered["Subscription Type"].isin(selected_subs)]

minimum_risk = st.sidebar.slider("Minimum Churn Probability", 0.0, 1.0, 0.0)
filtered = filtered[filtered["Churn Probability"] >= minimum_risk]

st.subheader("Customer Risk Distribution")
risk_counts = (
    filtered["Risk Category"].value_counts()
    .reindex(risk_options, fill_value=0)
    .rename_axis("Risk Category")
    .reset_index(name="Customers")
)
fig = px.bar(
    risk_counts, x="Risk Category", y="Customers",
    color="Risk Category", text="Customers"
)
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Customer Risk Table")
display_cols = [
    col for col in [
        "CustomerID", "Age", "Gender", "Tenure",
        "Support Calls", "Payment Delay", "Subscription Type",
        "Contract Length", "Total Spend", "Churn",
        "Churn Probability", "Risk Category"
    ] if col in filtered.columns
]

st.dataframe(
    filtered[display_cols].sort_values("Churn Probability", ascending=False),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Export Filtered Customers",
    filtered.to_csv(index=False).encode("utf-8"),
    "customer_intelligence.csv",
    "text/csv"
)


import os
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from churn_utils import load_data, prepare_data

st.set_page_config(page_title="Customer Segmentation", page_icon="🧩", layout="wide")

css = "assets/style.css"
if os.path.exists(css):
    with open(css, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🧩 Customer Segmentation")
st.write("Group customers by similarities in their behaviour.")

df = prepare_data(load_data())

candidate_features = [
    "Age", "Tenure", "Usage Frequency", "Support Calls",
    "Payment Delay", "Total Spend", "Last Interaction"
]
features = [col for col in candidate_features if col in df.columns]

if len(features) < 2:
    st.error("At least two numeric customer features are required.")
    st.stop()

st.sidebar.subheader("Clustering Settings")
k = st.sidebar.slider("Number of Segments", 2, 6, 3)

work = df[features].copy()
for col in features:
    work[col] = pd.to_numeric(work[col], errors="coerce")
    work[col] = work[col].fillna(work[col].median())

scaler = StandardScaler()
scaled_data = scaler.fit_transform(work)

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Customer Segment"] = kmeans.fit_predict(scaled_data) + 1

a, b = st.columns(2)
a.metric("Customers Segmented", f"{len(df):,}")
b.metric("Number of Segments", k)

st.divider()
st.subheader("Segment Sizes")

segment_counts = (
    df["Customer Segment"].value_counts()
    .sort_index()
    .rename_axis("Customer Segment")
    .reset_index(name="Customers")
)
fig = px.bar(
    segment_counts, x="Customer Segment", y="Customers",
    color="Customer Segment", text="Customers"
)
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Segment Behaviour")
summary = df.groupby("Customer Segment")[features].mean().round(2)

if "Churn" in df.columns:
    summary["Churn Rate (%)"] = (
        df.groupby("Customer Segment")["Churn"].mean() * 100
    ).round(2)

st.dataframe(summary, use_container_width=True)

x_feature = st.selectbox("Horizontal Axis", features, index=0)
y_feature = st.selectbox("Vertical Axis", features, index=min(1, len(features) - 1))

plot_df = df.copy()
plot_df[x_feature] = pd.to_numeric(plot_df[x_feature], errors="coerce")
plot_df[y_feature] = pd.to_numeric(plot_df[y_feature], errors="coerce")

fig = px.scatter(
    plot_df.sample(min(5000, len(plot_df)), random_state=42),
    x=x_feature, y=y_feature, color="Customer Segment",
    hover_data=["CustomerID"] if "CustomerID" in df.columns else None,
    title="Customer Segment Map"
)
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

st.download_button(
    "Download Segmented Customers",
    df.to_csv(index=False).encode("utf-8"),
    "customer_segments.csv",
    "text/csv"
)
