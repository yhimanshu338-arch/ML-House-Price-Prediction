
import streamlit as st
import pandas as pd
import joblib

# Load the saved model, scaler, and polynomial features
model = joblib.load('polynomial_regression_model.pkl')
scaler = joblib.load('scaler.pkl')
poly = joblib.load('polynomial_features.pkl')

st.title('California Housing Price Prediction')
st.write('Enter the details below to predict the median house value.')

# Input fields
med_inc = st.number_input('Median Income (MedInc)', value=3.879)
house_age = st.number_input('House Age (HouseAge)', value=28.64)
ave_rooms = st.number_input('Average Number of Rooms (AveRooms)', value=5.42)
ave_bedrooms = st.number_input('Average Number of Bedrooms (AveBedrms)', value=1.09)
population = st.number_input('Population (Population)', value=1425.4)
ave_occup = st.number_input('Average Occupancy (AveOccup)', value=3.07)
latitude = st.number_input('Latitude (Latitude)', value=35.63)
longitude = st.number_input('Longitude (Longitude)', value=-119.57)

if st.button('Predict'):
    # Create a DataFrame from the input
    input_data = pd.DataFrame([{
        'MedInc': med_inc,
        'HouseAge': house_age,
        'AveRooms': ave_rooms,
        'AveBedrms': ave_bedrooms,
        'Population': population,
        'AveOccup': ave_occup,
        'Latitude': latitude,
        'Longitude': longitude
    }])

    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Transform with polynomial features
    input_data_poly = poly.transform(input_data_scaled)

    # Make prediction
    prediction = model.predict(input_data_poly)

    st.success(f'Predicted Median House Value: ${prediction[0]*100000:.2f}')
