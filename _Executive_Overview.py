
import streamlit as st
import pandas as pd
import plotly.express as px

from churn_utils import load_data, prepare_data


st.set_page_config(
    page_title="Executive Overview",
    page_icon="📊",
    layout="wide"
)


# Load dataset
@st.cache_data
def get_data():
    return prepare_data(load_data())


try:
    df = get_data()
except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()


# Page heading
st.title("📊 Executive Overview")
st.write(
    "A high-level view of customer retention, churn behaviour, "
    "and subscription performance."
)

st.divider()


# Sidebar filters
st.sidebar.subheader("Overview Filters")

filtered_df = df.copy()

if "Subscription Type" in df.columns:
    subscription_options = sorted(
        df["Subscription Type"].dropna().unique().tolist()
    )

    selected_subscription = st.sidebar.multiselect(
        "Subscription Type",
        subscription_options,
        default=subscription_options
    )

    filtered_df = filtered_df[
        filtered_df["Subscription Type"].isin(selected_subscription)
    ]

if "Contract Length" in df.columns:
    contract_options = sorted(
        filtered_df["Contract Length"].dropna().unique().tolist()
    )

    selected_contract = st.sidebar.multiselect(
        "Contract Length",
        contract_options,
        default=contract_options
    )

    filtered_df = filtered_df[
        filtered_df["Contract Length"].isin(selected_contract)
    ]


if filtered_df.empty:
    st.warning("No customers match the selected filters.")
    st.stop()


# KPI calculations
total = len(filtered_df)
churned = int((filtered_df["Churn"] == 1).sum())
retained = int((filtered_df["Churn"] == 0).sum())
rate = filtered_df["Churn"].mean() * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total:,}")
col2.metric("Churned Customers", f"{churned:,}")
col3.metric("Retained Customers", f"{retained:,}")
col4.metric("Churn Rate", f"{rate:.2f}%")


st.divider()


# Churn by age
left, right = st.columns(2)

with left:
    st.subheader("Churn by Age")

    if "Age" in filtered_df.columns:
        age_data = filtered_df.copy()

        age_data["Age Group"] = pd.cut(
            age_data["Age"],
            bins=[0, 20, 30, 40, 50, 60, 120],
            labels=[
                "Under 20",
                "20–30",
                "31–40",
                "41–50",
                "51–60",
                "Above 60"
            ],
            include_lowest=True
        )

        age_churn = (
            age_data.groupby("Age Group", observed=False)["Churn"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            age_churn,
            x="Age Group",
            y="Churn Rate",
            text_auto=".1f",
            title="Churn Rate by Age Group"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Churn Rate (%)"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Age column not found.")


with right:
    st.subheader("Churn by Subscription")

    if "Subscription Type" in filtered_df.columns:
        subscription_churn = (
            filtered_df.groupby("Subscription Type")["Churn"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            subscription_churn,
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
    else:
        st.info("Subscription Type column not found.")


# Contract analytics
st.divider()
st.subheader("📄 Contract Performance")

if "Contract Length" in filtered_df.columns:
    contract_data = (
        filtered_df.groupby("Contract Length")
        .agg(
            Customers=("Churn", "size"),
            Churned=("Churn", "sum"),
            Churn_Rate=("Churn", "mean")
        )
        .reset_index()
    )

    contract_data["Churn Rate"] = (
        contract_data["Churn_Rate"] * 100
    ).round(2)

    contract_data = contract_data.drop(columns=["Churn_Rate"])

    st.dataframe(
        contract_data,
        use_container_width=True,
        hide_index=True
    )


# Customer preview
st.divider()
st.subheader("👥 Filtered Customer Records")

st.dataframe(
    filtered_df.head(20),
    use_container_width=True,
    hide_index=True
)

st.caption("Customer Churn AI | Executive Overview")
