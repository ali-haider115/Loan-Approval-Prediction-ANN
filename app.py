
# 1. Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# 2. Page Configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# 3. Load Saved Files
@st.cache_resource
def load_files():
    model = tf.keras.models.load_model("model/ann_model.keras")
    scaler = joblib.load("model/scaler.pkl")
    feature_columns = joblib.load("model/feature_columns.pkl")
    metadata = joblib.load("model/input_metadata.pkl")

    return model, scaler, feature_columns, metadata

model, scaler, feature_columns, metadata = load_files()

# 4. Application Title
st.title("🏦 Loan Approval Prediction System")
st.write("Enter your information below to predict loan approval.")

st.divider()

# 5. Input Form
st.subheader("Loan Information")

input_data = {}

numeric_features = metadata["numeric_features"]
categorical_features = metadata["categorical_features"]

# Divide features into two columns
left_features = numeric_features + categorical_features[:len(categorical_features)//2]
right_features = categorical_features[len(categorical_features)//2:]

# Split numerical features equally between columns
left_numeric = numeric_features[:len(numeric_features)//2]
right_numeric = numeric_features[len(numeric_features)//2:]

left_features = left_numeric + categorical_features[:len(categorical_features)//2]
right_features = right_numeric + categorical_features[len(categorical_features)//2:]

# Create two columns
col1, col2 = st.columns(2, gap="large")

# Left Column
with col1:

    st.markdown("### Personal & Financial Details")

    for col in left_features:

        if col in numeric_features:
            value = st.number_input(
                f"Enter {col}",
                value=0.0,
                key=col
            )

        else:
            value = st.selectbox(
                f"Select {col}",
                metadata["categorical_options"][col],
                key=col
            )

        input_data[col] = value

# Right Column
with col2:

    st.markdown("### Additional Details")

    for col in right_features:

        if col in numeric_features:
            value = st.number_input(
                f"Enter {col}",
                value=0.0,
                key=col
            )

        else:
            value = st.selectbox(
                f"Select {col}",
                metadata["categorical_options"][col],
                key=col
            )

        input_data[col] = value

st.divider()

# 6. Prediction Button
if st.button("Predict Loan Approval", type="primary", use_container_width=True):

    input_df = pd.DataFrame([input_data])

    input_df = pd.get_dummies(input_df, drop_first=True)

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled, verbose=0)[0][0]

    st.subheader("Prediction Result")

    st.metric(
        "Approval Probability",
        f"{prediction * 100:.2f}%"
    )

    if prediction > 0.5:
        st.success("Loan Approved!")
    else:
        st.error("Loan Not Approved!")

st.divider()

st.caption("Loan Approval Prediction System | Artificial Neural Network")
