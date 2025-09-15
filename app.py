import streamlit as st
import pandas as pd
import joblib

# Load your trained model
model = joblib.load("bp_model.pkl")

# Load dataset to extract feature columns
df = pd.read_csv("Medicaldataset.csv")

# Define target column (update if different in your dataset)
target_col = "Result"

# Extract only the features used for training
X = df.drop(columns=[target_col], errors="ignore")

st.title("High Blood Pressure Prediction App")
st.write("Fill in the patient details below to predict the risk of high blood pressure.")

# Collect user inputs for every feature
user_inputs = {}
for col in X.columns:
    if df[col].dtype == "object":
        options = df[col].dropna().unique().tolist()
        user_inputs[col] = st.selectbox(f"{col}", options)
    else:
        if col in ["CK-MB", "Troponin"]:  # decimals allowed
            min_val = float(df[col].min()) if not pd.isna(df[col].min()) else 0.0
            max_val = float(df[col].max()) if not pd.isna(df[col].max()) else 100.0
            default_val = float(df[col].mean()) if not pd.isna(df[col].mean()) else 0.0
            user_inputs[col] = st.number_input(f"{col}", min_value=min_val, max_value=max_val, value=default_val, format="%.3f")
        else:
            min_val = int(df[col].min()) if not pd.isna(df[col].min()) else 0
            max_val = int(df[col].max()) if not pd.isna(df[col].max()) else 1000
            default_val = int(df[col].mean()) if not pd.isna(df[col].mean()) else 0
            user_inputs[col] = st.number_input(f"{col}", min_value=min_val, max_value=max_val, value=default_val)

# Convert to DataFrame
input_data = pd.DataFrame([user_inputs])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0][1]
    else:
        probability = None

    if prediction == 1:
        st.error(f"⚠️ High risk of High Blood Pressure" + (f" (Probability: {probability:.2f})" if probability else ""))
    else:
        st.success(f"✅ Low risk of High Blood Pressure" + (f" (Probability: {probability:.2f})" if probability else ""))
