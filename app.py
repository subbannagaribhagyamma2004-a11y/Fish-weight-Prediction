import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

st.title("🐟 Fish Weight Prediction App")

# ===== USER INPUTS =====
fish_id = st.number_input("Fish ID", value=1)
length1 = st.number_input("Length1 (cm)")
length2 = st.number_input("Length2 (cm)")
length3 = st.number_input("Length3 (cm)")
height = st.number_input("Height (cm)")
width = st.number_input("Width (cm)")
girth = st.number_input("Girth (cm)")
age = st.number_input("Age (years)")
water_temp = st.number_input("Water Temperature (°C)")

species = st.selectbox(
    "Species",
    ["Perch", "Pike", "Roach", "Salmon", "Smelt", "Whitefish"]
)

# ===== FEATURE ENGINEERING (VERY IMPORTANT) =====
volume_proxy = length1 * length2 * length3
log_volume = np.log1p(volume_proxy)
length_sq = length1 ** 2
length_cu = length1 ** 3
length_x_girth = length1 * girth

# Avoid divide by zero
if length1 != 0:
    condition_factor = (weight := 1)  # dummy safe value
else:
    condition_factor = 0

# ===== CREATE DATAFRAME WITH ALL 21 FEATURES =====
columns = [
    'fish_id', 'length1_cm', 'length2_cm', 'length3_cm', 'height_cm',
    'width_cm', 'girth_cm', 'age_years', 'water_temp_c',
    'volume_proxy', 'log_volume', 'length_sq', 'length_cu',
    'length_x_girth',
    'species_Perch', 'species_Pike', 'species_Roach',
    'species_Salmon', 'species_Smelt', 'species_Whitefish',
    'condition_factor'
]

input_df = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)

# Fill numeric values
input_df['fish_id'] = fish_id
input_df['length1_cm'] = length1
input_df['length2_cm'] = length2
input_df['length3_cm'] = length3
input_df['height_cm'] = height
input_df['width_cm'] = width
input_df['girth_cm'] = girth
input_df['age_years'] = age
input_df['water_temp_c'] = water_temp

# Fill engineered features
input_df['volume_proxy'] = volume_proxy
input_df['log_volume'] = log_volume
input_df['length_sq'] = length_sq
input_df['length_cu'] = length_cu
input_df['length_x_girth'] = length_x_girth
input_df['condition_factor'] = condition_factor

# One-hot encoding for species
species_col = "species_" + species
if species_col in input_df.columns:
    input_df[species_col] = 1

# ===== PREDICTION =====
if st.button("Predict Weight"):
    prediction = model.predict(input_df)
    st.success(f"Predicted Fish Weight: {prediction[0]:.2f}")