import streamlit as st
import pandas as pd
import joblib

bundle = joblib.load("model.pkl")
model, columns = bundle["model"], bundle["columns"]
data = pd.read_csv("clean.csv")

st.title("Used Car Price Predictor (Tashkent)")
brand = st.selectbox("Car model", sorted(data["brand_model"].unique()))
year = st.number_input("Year", 1995, 2026, 2018)
mileage = st.number_input("Mileage (km)", 0, 500000, 100000, step=1000)
fuel = st.selectbox("Fuel", sorted(data["fuel"].unique()))
trans = st.selectbox("Transmission", sorted(data["transmission"].unique()))

if st.button("Predict price"):
    row = pd.DataFrame([{"brand_model": brand, "year": year, "mileage_km": mileage, "fuel": fuel, "transmission": trans}])
    X = pd.get_dummies(row).reindex(columns=columns, fill_value=0)
    price = model.predict(X)[0]
    st.success(f"Estimated price: ${max(price, 0):,.0f}")
