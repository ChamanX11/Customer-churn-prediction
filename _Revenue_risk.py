
import os
import streamlit as st
import pandas as pd
import plotly.express as px

from churn_utils import load_data, prepare_data

st.set_page_config(page_title="Revenue Risk", page_icon="💰", layout="wide")

css = "assets/style.css"
if os.path.exists(css):
    with open(css, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("💰 Revenue Risk Analytics")
st.write("Understand customer spending associated with churn.")

df = prepare_data(load_data())

if "Total Spend" not in df.columns or "Churn" not in df.columns:
    st.error("Dataset must contain Total Spend and Churn columns.")
    st.stop()

df["Total Spend"] = pd.to_numeric(df["Total Spend"], errors="coerce")
df = df.dropna(subset=["Total Spend", "Churn"])

churned = df[df["Churn"] == 1]
retained = df[df["Churn"] == 0]

churned_spend = churned["Total Spend"].sum()
retained_spend = retained["Total Spend"].sum()
avg_churned_spend = churned["Total Spend"].mean() if len(churned) else 0
avg_retained_spend = retained["Total Spend"].mean() if len(retained) else 0

a, b, c = st.columns(3)
a.metric("Churned Customer Spend", f"{churned_spend:,.2f}")
b.metric("Average Spend — Churned", f"{avg_churned_spend:,.2f}")
c.metric("Average Spend — Retained", f"{avg_retained_spend:,.2f}")

st.info(
    "Total Spend is the spending recorded in the dataset. "
    "It should not be interpreted as monthly recurring revenue."
)

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Spend by Churn Status")
    spend_status = pd.DataFrame({
        "Customer Status": ["Churned", "Retained"],
        "Total Spend": [churned_spend, retained_spend]
    })
    fig = px.bar(
        spend_status, x="Customer Status", y="Total Spend",
        color="Customer Status", text_auto=".2s"
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Spend Distribution")
    fig = px.box(
        df, x="Churn", y="Total Spend",
        color="Churn", points="outliers",
        labels={"Churn": "Churn (0 = No, 1 = Yes)"}
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Spending by Subscription")

if "Subscription Type" in df.columns:
    subscription_spend = (
        df.groupby("Subscription Type")
        .agg(
            Customers=("Churn", "size"),
            Total_Spend=("Total Spend", "sum"),
            Average_Spend=("Total Spend", "mean"),
            Churn_Rate=("Churn", "mean")
        )
        .reset_index()
    )
    subscription_spend["Churn Rate (%)"] = (
        subscription_spend.pop("Churn_Rate") * 100
    ).round(2)
    subscription_spend["Average_Spend"] = subscription_spend["Average_Spend"].round(2)

    st.dataframe(subscription_spend, use_container_width=True, hide_index=True)

    fig = px.bar(
        subscription_spend,
        x="Subscription Type", y="Total_Spend",
        color="Churn Rate (%)",
        title="Total Recorded Spend by Subscription"
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

st.download_button(
    "Download Revenue Risk Data",
    df.to_csv(index=False).encode("utf-8"),
    "revenue_risk_data.csv",
    "text/csv"
)
