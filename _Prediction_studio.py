import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Prediction Studio",
    page_icon="🔮",
    layout="wide"
)

# Load CSS
if os.path.exists("assets/style.css"):
    with open("assets/style.css", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

st.title("🔮 Prediction Studio")
st.write("Predict customer churn using Machine Learning.")

# Load model
model_path = "models/churn_model.joblib"

if not os.path.exists(model_path):
    st.error("Model not found. Run python train.py")
    st.stop()

model_info = joblib.load(model_path)
model = model_info["model"]

# Input form
st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )
        tenure = st.number_input(
            "Tenure", 0, 100, 12
        )
        usage = st.number_input(
            "Usage Frequency", 0, 100, 20
        )

    with col2:
        support = st.number_input(
            "Support Calls", 0, 100, 2
        )
        delay = st.number_input(
            "Payment Delay", 0, 100, 5
        )
        subscription = st.selectbox(
            "Subscription Type",
            ["Basic", "Standard", "Premium"]
        )
        contract = st.selectbox(
            "Contract Length",
            ["Monthly", "Quarterly", "Annual"]
        )

    with col3:
        spend = st.number_input(
            "Total Spend", 0.0, 100000.0, 500.0
        )
        interaction = st.number_input(
            "Last Interaction", 0, 365, 10
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )

# Prediction
if submitted:

    customer = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Usage Frequency": usage,
        "Support Calls": support,
        "Payment Delay": delay,
        "Subscription Type": subscription,
        "Contract Length": contract,
        "Total Spend": spend,
        "Last Interaction": interaction
    }])

    try:
        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error("High Risk: Customer likely to churn")
            else:
                st.success("Customer likely to be retained")

        with col2:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        if probability >= 0.70:
            st.warning(
                "Suggested action: Prioritize customer retention."
            )
        elif probability >= 0.40:
            st.info(
                "Suggested action: Monitor customer engagement."
            )
        else:
            st.success(
                "Suggested action: Continue regular engagement."
            )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
