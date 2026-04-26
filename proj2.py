import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Load Data
df = pd.read_csv("data.csv")

# Features & Target
X = df[['area', 'rooms', 'person']]
y = df['price']

# Train Model
model = LinearRegression()
model.fit(X, y)

# Streamlit UI
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction App")
st.write("Enter details to predict house price")

# Sidebar Inputs
st.sidebar.header("Input Features")

area = st.sidebar.slider("Area (sq ft)", 1000, 5000, 2500)
rooms = st.sidebar.slider("Number of Rooms", 1, 5, 3)
person = st.sidebar.slider("Number of Persons", 1, 10, 4)

# Display Input
st.subheader("Your Input:")
st.write(f"Area: {area}")
st.write(f"Rooms: {rooms}")
st.write(f"Persons: {person}")

# Prediction
if st.button("Predict Price"):
    input_data = np.array([[area, rooms, person]])
    prediction = model.predict(input_data)

    st.success(f"💰 Estimated Price: ₹ {prediction[0]:,.2f}")

#  Show Dataset
if st.checkbox("Show Dataset"):
    st.write(df)