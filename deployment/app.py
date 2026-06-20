
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("../model_building/tourism_model.pkl")

st.title("Visit With Us - Wellness Package Predictor")

uploaded_file = st.file_uploader(
    "Upload Customer Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    predictions = model.predict(df)

    df["Predicted_Purchase"] = predictions

    st.subheader("Prediction Results")

    st.dataframe(df)

    st.download_button(
        "Download Predictions",
        df.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv"
    )
