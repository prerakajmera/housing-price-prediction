import streamlit as st
import pandas as pd
import joblib

st.title("🏠 Housing Price Prediction App")

# Load model and pipeline
model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")

st.sidebar.header("Enter Housing Details")

longitude = st.sidebar.number_input("Longitude")
latitude = st.sidebar.number_input("Latitude")
housing_median_age = st.sidebar.number_input("Housing Median Age")
total_rooms = st.sidebar.number_input("Total Rooms")
total_bedrooms = st.sidebar.number_input("Total Bedrooms")
population = st.sidebar.number_input("Population")
households = st.sidebar.number_input("Households")
median_income = st.sidebar.number_input("Median Income")

ocean_proximity = st.sidebar.selectbox(
    "Ocean Proximity",
    ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

if st.sidebar.button("Predict"):

    input_data = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }])

    transformed = pipeline.transform(input_data)
    prediction = model.predict(transformed)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
