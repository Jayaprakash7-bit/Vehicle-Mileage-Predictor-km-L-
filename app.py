
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title=' Vehicle Mileage Predictor', page_icon='🚗', layout='centered'
)

# 1. Load saved model from model.py
if not os.path.exists('mpg_model.pkl'):
  st.error("Model file 'mpg_model.pkl' not found! Please run 'python model.py' first.")
  st.stop()

saved_data = joblib.load('mpg_model.pkl')
linear_model = saved_data['linear_model']
feature_columns = saved_data['feature_columns']
weight = saved_data['default_weight']

st.title('🚗  Vehicle Mileage Predictor (km/L)')
st.write(
    'Enter vehicle details in **Indian units (cc, BHP, km/h)** '
    'to predict mileage in **km/L** and fuel cost in **₹**.'
)

st.divider()

# 2. User input controls
st.subheader('Vehicle Specifications')
col1, col2 = st.columns(2)

with col1:
  cylinders = st.selectbox('Cylinders', [3, 4, 5, 6, 8], index=1)
  displacement_cc = st.slider('Engine Capacity (cc)', 800, 5000, 1200, step=100)
  horsepower = st.slider('Max Power (BHP)', 45.0, 300.0, 85.0, step=5.0)
  accel_100kmh = st.slider('0–100 km/h Pickup Time (sec)', 6.0, 25.0, 13.5, step=0.5)

with col2:
  full_year = st.slider('Manufacturing Year', 1950, 2026, 2022)
  continent = st.selectbox(
      'Origin Continent',
      ['Asia', 'Europe', 'North America', 'South America', 'Africa'],
  )
  fuel_price = st.number_input('Petrol Price (₹ / Litre)', 50.0, 150.0, 101.0, step=0.5)

# 3. Convert Indian inputs to the exact format expected by linear_model
displacement = displacement_cc / 16.3871
acceleration = accel_100kmh / 1.035
model_year = int(np.clip(full_year - 1900, 70, 82))

origin_2 = 1 if continent == 'Europe' else 0
origin_3 = 1 if continent in ['Asia', 'Africa'] else 0

input_data = pd.DataFrame(
    [{
        'cylinders': cylinders,
        'displacement': displacement,
        'horsepower': horsepower,
        'weight': weight,
        'acceleration': acceleration,
        'model_year': model_year,
        'power_to_weight': horsepower / weight,
        'disp_per_cyl': displacement / cylinders,
        'weight_per_cyl': weight / cylinders,
        'car_age': 83 - model_year,
        'origin_2': origin_2,
        'origin_3': origin_3,
    }]
)[feature_columns]

# 4. Predict mileage and running cost on button click
if st.button('Calculate Mileage & Cost', type='primary', use_container_width=True):
  predicted_mpg = max(5.0, linear_model.predict(input_data)[0])
  predicted_kml = predicted_mpg * 0.425144
  cost_per_km = fuel_price / predicted_kml
  category = 'High Mileage (> 9.8 km/L)' if predicted_mpg > 23 else 'Low Mileage (≤ 9.8 km/L)'

  st.divider()
  res1, res2, res3 = st.columns(3)
  res1.metric('Predicted Mileage', f'{predicted_kml:.2f} km/L')
  res2.metric('Running Cost', f'₹ {cost_per_km:.2f} / km')
  res3.metric('Efficiency Class', category)