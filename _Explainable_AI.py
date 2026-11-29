import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide"
)

# Load CSS
if os.path.exists("assets/style.css"):
    with open("assets/style.css", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

st.title("🧠 Explainable AI")

st.write(
    "Understand which customer features influence "
    "the Random Forest model."
)

# Load model
model_path = "models/churn_model.joblib"

if not os.path.exists(model_path):
    st.error("Model not found. Run python train.py")
    st.stop()

info = joblib.load(model_path)
model = info["model"]

try:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    features = preprocessor.get_feature_names_out()
    values = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": values
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

except Exception as error:
    st.error(f"Unable to calculate importance: {error}")
    st.stop()

# Clean feature names
importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("numeric__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
)

# Feature selection
top_n = st.slider(
    "Number of features",
    5,
    min(30, len(importance_df)),
    min(15, len(importance_df))
)

top_features = importance_df.head(top_n)

# Chart
st.subheader("Feature Importance")

fig = px.bar(
    top_features.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    color_continuous_scale=["#2563eb", "#818cf8"],
    title="Most Important Features"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    coloraxis_showscale=False
)

st.plotly_chart(fig, use_container_width=True)

# Table
st.subheader("Feature Importance Table")

st.dataframe(
    top_features,
    use_container_width=True,
    hide_index=True
)

# Download
st.download_button(
    "Download Feature Importance",
    importance_df.to_csv(index=False),
    "feature_importance.csv",
    "text/csv"
)

st.info(
    "Feature importance shows how useful a feature was "
    "to the fitted Random Forest. It does not prove "
    "causation or indicate the direction of its effect."
)
