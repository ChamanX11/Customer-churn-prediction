
import streamlit as st
import pandas as pd
import plotly.express as px
import os

from churn_utils import load_data, prepare_data


# Page settings
st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📈",
    layout="wide"
)


# Load CSS theme
css_path = os.path.join("assets", "style.css")

if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )


# Load dataset
@st.cache_data
def get_data():
    return prepare_data(load_data())


try:
    df = get_data()
except Exception as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.stop()

st.write("Churn data type:", df["Churn"].dtype)

st.write(
    "Actual churn values:",
    df["Churn"].value_counts(dropna=False)
)

st.write(
    "Churn percentages:",
    df["Churn"].value_counts(normalize=True, dropna=False) * 100
)
# Page heading
st.title("📈 Churn Analytics")
st.write(
    "Explore customer churn patterns and discover "
    "the factors associated with customer loss."
)

st.divider()


# Sidebar filters
st.sidebar.subheader("Analytics Filters")

filtered_df = df.copy()

if "Gender" in df.columns:
    genders = sorted(df["Gender"].dropna().unique().tolist())

    selected_genders = st.sidebar.multiselect(
        "Select Gender",
        genders,
        default=genders
    )

    filtered_df = filtered_df[
        filtered_df["Gender"].isin(selected_genders)
    ]

if "Subscription Type" in df.columns:
    subscriptions = sorted(
        df["Subscription Type"].dropna().unique().tolist()
    )

    selected_subscriptions = st.sidebar.multiselect(
        "Subscription Type",
        subscriptions,
        default=subscriptions
    )

    filtered_df = filtered_df[
        filtered_df["Subscription Type"].isin(selected_subscriptions)
    ]

if filtered_df.empty:
    st.warning("No customers match the selected filters.")
    st.stop()


# KPI cards
total = len(filtered_df)
churned = int((filtered_df["Churn"] == 1).sum())
churn_rate = filtered_df["Churn"].mean() * 100
avg_support = filtered_df["Support Calls"].mean()
avg_delay = filtered_df["Payment Delay"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total:,}")
col2.metric("Churned Customers", f"{churned:,}")
col3.metric("Churn Rate", f"{churn_rate:.2f}%")
col4.metric("Avg. Support Calls", f"{avg_support:.1f}")


st.divider()


# Chart 1: Churn distribution
left, right = st.columns(2)

with left:
    st.subheader("Customer Churn Distribution")

    churn_counts = (
        filtered_df["Churn"]
        .map({0: "Retained", 1: "Churned"})
        .value_counts()
        .rename_axis("Customer Status")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        churn_counts,
        names="Customer Status",
        values="Customers",
        hole=0.55,
        title="Retained vs Churned"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)


# Chart 2: Subscription type
with right:
    st.subheader("Churn by Subscription")

    if "Subscription Type" in filtered_df.columns:
        subscription_data = (
            filtered_df.groupby("Subscription Type")["Churn"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            subscription_data,
            x="Subscription Type",
            y="Churn Rate",
            color="Subscription Type",
            text_auto=".1f",
            title="Subscription-wise Churn Rate"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Churn Rate (%)",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)


st.divider()


# Chart 3: Support calls and churn
st.subheader("☎️ Support Calls vs Churn")

if "Support Calls" in filtered_df.columns:
    support_data = (
        filtered_df.groupby("Support Calls")["Churn"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.line(
        support_data,
        x="Support Calls",
        y="Churn Rate",
        markers=True,
        title="Churn Rate by Number of Support Calls"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="Churn Rate (%)"
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()


# Chart 4: Payment delay
st.subheader("💳 Payment Delay Analysis")

if "Payment Delay" in filtered_df.columns:
    payment_data = (
        filtered_df.groupby("Payment Delay")["Churn"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.scatter(
        payment_data,
        x="Payment Delay",
        y="Churn Rate",
        title="Payment Delay vs Churn Rate",
        labels={
            "Payment Delay": "Payment Delay",
            "Churn Rate": "Churn Rate (%)"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()


# Chart 5: Contract length
st.subheader("📄 Churn by Contract Length")

if "Contract Length" in filtered_df.columns:
    contract_data = (
        filtered_df.groupby("Contract Length")["Churn"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        contract_data,
        x="Contract Length",
        y="Churn Rate",
        color="Churn Rate",
        text_auto=".1f",
        title="Contract-wise Churn Rate"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="Churn Rate (%)"
    )

    st.plotly_chart(fig, use_container_width=True)


# Analytics summary
st.divider()
st.subheader("📋 Analytics Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric("Average Payment Delay", f"{avg_delay:.1f}")

with col2:
    st.metric("Average Support Calls", f"{avg_support:.1f}")

st.caption(
    "Customer Churn AI | Churn Analytics | "
    "Patterns describe associations, not necessarily causes."
)
