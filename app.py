
import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

from churn_utils import load_data, prepare_data

def load_css():

    with open("assets/style.css", encoding="utf-8") as file:

        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )


load_css()
# Page configuration
st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load custom CSS
def load_css():
    css_path = "assets/style.css"

    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css()



@st.cache_data
def get_dataset():
    data = load_data()
    result = prepare_data(data)

    return result

df = get_dataset()
if not isinstance(df, pd.DataFrame):
    st.error(f"Expected DataFrame, but got {type(df)}")
    st.stop()

st.success("Dataset loaded successfully!")
st.write("Dataset shape:", df.shape)
st.write("Dataset preview:")
st.dataframe(df.head())


try:
    df = get_dataset()
except Exception as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.info(
        "Check that your CSV file is located at "
        "data/Customer_churn.csv"
    )
    st.stop()


# Load trained model
model_path = "models/churn_model.joblib"

if os.path.exists(model_path):
    model_info = joblib.load(model_path)
else:
    model_info = None


# Sidebar
st.sidebar.title("🧠 Churn Intelligence")
st.sidebar.caption("AI-Powered Customer Analytics")
st.sidebar.divider()

st.sidebar.success("Dataset loaded successfully")

if model_info:
    st.sidebar.success("ML Model is ready")
else:
    st.sidebar.warning("Model not found. Run: python train.py")


# Main dashboard
st.title("📊 Customer Churn Intelligence")
st.write(
    "Monitor customer retention, understand churn patterns, "
    "and identify customers who may leave."
)

st.caption("AI + Machine Learning + Data Science Analytics")

st.divider()


# KPI calculations
total_customers = len(df)

churned_customers = int((df["Churn"] == 1).sum())
retained_customers = int((df["Churn"] == 0).sum())
if "Churn" in df.columns and len(df) > 0:
    churn_rate = round(df["Churn"].mean() * 100, 2)
else:
    churn_rate = 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned_customers:,}")
col3.metric("Retained Customers", f"{retained_customers:,}")
col4.metric("Churn Rate", f"{churn_rate:.2f}%")


st.divider()


# Charts
left, right = st.columns(2)

# with left:
#     st.subheader("Customer Churn Distribution")

#     churn_chart = pd.DataFrame({
#         "Customer Status": ["Retained", "Churned"],
#         "Customers": [retained_customers, churned_customers]
#     })

#     fig = px.pie(
#         churn_chart,
#         names="Customer Status",
#         values="Customers",
#         hole=0.60,
#         title="Retained vs Churned Customers"
#     )

#     fig.update_layout(
#         template="plotly_dark",
#         paper_bgcolor="rgba(0,0,0,0)",
#         plot_bgcolor="rgba(0,0,0,0)",
#         font_color="#e5e7eb"
#     )

#     st.plotly_chart(fig, use_container_width=True)
#     fig.update_traces(
#     selector=dict(name="Retained"),
#     name="Retained"
# )



with left:
    st.subheader("Customer Churn Distribution")

    churn_chart = pd.DataFrame({
        "Customer Status": ["Retained", "Churned"],
        "Customers": [retained_customers, churned_customers]
    })

    fig = px.pie(
        churn_chart,
        names="Customer Status",
        values="Customers",
        hole=0.60,
        title="Retained vs Churned Customers",
        color="Customer Status",
        color_discrete_map={
            "Retained": "#60A5FA",
            "Churned": "#FB923C"
        }
    )

    # Keep the pie chart on the left
    fig.update_traces(
        domain=dict(x=[0, 0.70], y=[0, 1]),
        textinfo="percent",
        textposition="inside"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#2B313E"),
        showlegend=False,
        margin=dict(l=10, r=10, t=50, b=10)
    )

    # Custom Retained legend
    fig.add_shape(
        type="rect",
        xref="paper", yref="paper",
        x0=0.76, x1=0.81,
        y0=0.62, y1=0.67,
        fillcolor="#60A5FA",
        line=dict(width=0)
    )

    fig.add_annotation(
        x=0.84, y=0.645,
        xref="paper", yref="paper",
        text="Retained",
        showarrow=False,
        xanchor="left",
        font=dict(color="#60A5FA", size=14)
    )

    # Custom Churned legend
    fig.add_shape(
        type="rect",
        xref="paper", yref="paper",
        x0=0.76, x1=0.81,
        y0=0.47, y1=0.52,
        fillcolor="#FB923C",
        line=dict(width=0)
    )

    fig.add_annotation(
        x=0.84, y=0.495,
        xref="paper", yref="paper",
        text="Churned",
        showarrow=False,
        xanchor="left",
        font=dict(color="#FB923C", size=14)
    )

    st.plotly_chart(fig, use_container_width=True)


with right:
    st.subheader("Churn by Contract Length")

    if "Contract Length" in df.columns:
        contract_churn = (
            df.groupby("Contract Length")["Churn"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig2 = px.bar(
            contract_churn,
            x="Contract Length",
            y="Churn Rate",
            color="Churn Rate",
            title="Churn Rate by Contract Length",
            text_auto=".1f"
        )

        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e5e7eb",
            yaxis_title="Churn Rate (%)"
        )

        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Contract Length column is not available.")


# Recent customer records
st.divider()
st.subheader("👥 Customer Data Preview")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)


# Model performance
st.divider()
st.subheader("🤖 Machine Learning Model")

if model_info:
    st.metric(
        "Test Accuracy",
        f"{model_info['accuracy'] * 100:.2f}%"
    )

    st.metric(
        "ROC-AUC Score",
        f"{model_info['roc_auc']:.3f}"
    )
else:
    st.warning(
        "The model has not been trained yet. "
        "Run python train.py in your terminal."
    )


st.caption("Customer Churn AI | Built with Python and Streamlit")

