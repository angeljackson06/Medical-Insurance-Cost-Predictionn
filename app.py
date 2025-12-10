import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("medical_insurance_model.sav", "rb"))

st.set_page_config(page_title="Medical Insurance Cost Prediction", layout="wide")
st.title("🏥 Medical Insurance Cost Prediction App")
st.write("Enter the details below to estimate the medical insurance cost.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=100, step=1)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, step=0.1)
    children = st.number_input("Number of Children", min_value=0, max_value=10, step=1)

with col2:
    sex = st.selectbox("Sex", ["male", "female"])
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

# Label Encoding EXACTLY like your notebook training
def encode_value(value, mapping):
    return mapping[value]

sex_map = {"male": 1, "female": 0}
smoker_map = {"yes": 1, "no": 0}
region_map = {"southeast": 0, "southwest": 1, "northwest": 2, "northeast": 3}

if st.button("Predict Insurance Cost"):

    # Prepare input in EXACT TRAINING ORDER
    input_data = np.array([[
        age,
        encode_value(sex, sex_map),
        bmi,
        children,
        encode_value(smoker, smoker_map),
        encode_value(region, region_map)
    ]])

    # Predict
    prediction = model.predict(input_data)[0]

    st.success(f"💰 Estimated Insurance Cost: **${prediction:,.2f}**")

st.write("---")
st.caption("Medical Insurance Cost Prediction | Streamlit App")
