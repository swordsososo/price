import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the model
@st.cache_resource
def load_model():
    return joblib.load("laptop_price_model")   # change path if you renamed the file

model = load_model()

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻")
st.title("💻 Laptop Price Predictor")
st.write("Enter the laptop specifications to get the predicted price.")

# Sidebar or main form
st.header("Laptop Specifications")

col1, col2 = st.columns(2)

with col1:
    brand = st.number_input("Brand (encoded)", min_value=0, max_value=50, value=0, step=1,
                            help="Use the same integer encoding used during training")
    spec_rating = st.number_input("Spec Rating", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
    Ram = st.number_input("RAM (GB)", min_value=2, max_value=64, value=8, step=2)
    Ram_type = st.number_input("RAM Type (encoded)", min_value=0, max_value=20, value=0, step=1)
    ROM = st.number_input("ROM / Storage (GB)", min_value=32, max_value=4000, value=512, step=32)
    ROM_type = st.number_input("ROM Type (encoded)", min_value=0, max_value=10, value=0, step=1)

with col2:
    display_size = st.number_input("Display Size (inches)", min_value=10.0, max_value=18.0, value=15.6, step=0.1)
    resolution_width = st.number_input("Resolution Width", min_value=1000, max_value=4000, value=1920, step=1)
    resolution_height = st.number_input("Resolution Height", min_value=700, max_value=3000, value=1080, step=1)
    OS = st.number_input("OS (encoded)", min_value=0, max_value=20, value=0, step=1)
    warranty = st.number_input("Warranty (years)", min_value=0, max_value=5, value=1, step=1)

# Prediction button
if st.button("Predict Price", type="primary"):
    # Create DataFrame with correct column order
    input_data = pd.DataFrame([[
        brand, spec_rating, Ram, Ram_type, ROM, ROM_type,
        display_size, resolution_width, resolution_height, OS, warranty
    ]], columns=model.feature_names_in_)

    prediction = model.predict(input_data)[0]

    st.success(f"**Predicted Price: ₹ {prediction:,.0f}**")   # or change currency symbol
    st.info("Note: Make sure categorical features use the exact same encoding as the training data.")

st.markdown("---")
st.caption("Model: GradientBoostingRegressor | Features must match training encoding")