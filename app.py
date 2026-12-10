"""Tashkent used-car price estimator.  Run:  py -m streamlit run app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from common import CURRENT_YEAR

st.set_page_config(page_title="Tashkent Car Price Estimator", page_icon="🚗", layout="wide")


@st.cache_resource
def load():
    return joblib.load("model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("clean.csv")


try:
    bundle, data = load(), load_data()
except FileNotFoundError:
    st.error("model.pkl / clean.csv not found. Run `py train.py cars_raw.csv` first.")
    st.stop()
model = bundle["model"]


def estimate(brand_model, year, km, fuel, trans):
    row = pd.DataFrame([{"age": CURRENT_YEAR - year, "mileage_km": km, "brand_model": brand_model,
                         "fuel": fuel, "transmission": trans}])
    p = float(model.predict(row)[0])
    k = 1.0 * bundle["spread"]            # ~68% of test cases fall inside this band
    return p, p * np.exp(-k), p * np.exp(k)


st.title("🚗 Tashkent Used-Car Price Estimator")
st.caption("Trained on real listings from avtoelon.uz and olx.uz · model: " + bundle["name"])
tab1, tab2, tab3 = st.tabs(["Estimate price", "Compare cars", "About the model"])

with tab1:
    left, right = st.columns([1, 1.3])
    with left:
        brand = st.selectbox("Brand", sorted(data.brand.unique()))
        models = sorted(data[data.brand == brand].brand_model.unique())
        bm = st.selectbox("Model", models, format_func=lambda s: s[len(brand):].strip() or s)
        sub = data[data.brand_model == bm]
        year = st.slider("Year", 1990, CURRENT_YEAR, int(sub.year.median()))
        km = st.number_input("Mileage (km)", 0, 1_000_000, int(sub.mileage_km.median()), step=1000)
        fuels = sorted(sub.fuel.unique())
        fuel = st.selectbox("Fuel", fuels)
        trans = st.selectbox("Transmission", sorted(sub.transmission.unique()))
        go = st.button("Predict price", type="primary", use_container_width=True)

    with right:
        if go:
            p, lo, hi = estimate(bm, year, km, fuel, trans)
            st.metric("Estimated price", f"${p:,.0f}")
            st.write(f"Likely range: **${lo:,.0f} – ${hi:,.0f}**")
            warns = []
            if len(sub) < 10:
                warns.append(f"Only {len(sub)} listings of this model in the data — low confidence.")
            if not sub.year.between(year - 3, year + 3).any():
                warns.append("No similar-year listings of this model in the data.")
            if km > sub.mileage_km.quantile(.98) or year < sub.year.min() or year > sub.year.max():
                warns.append("Inputs are outside the range the model has seen — treat with caution.")
            for w in warns:
                st.warning(w)
            near = sub[sub.year.between(year - 2, year + 2)]
            if len(near):
                st.write(f"Real listings of {bm}, ±2 years ({len(near)} found): "
                         f"median **${near.price_usd.median():,.0f}**, "
                         f"min ${near.price_usd.min():,.0f}, max ${near.price_usd.max():,.0f}")
            st.subheader("Where your car sits among real listings")
            plot = sub.rename(columns={"year": "Year", "price_usd": "Price (USD)"})[["Year", "Price (USD)"]]
            plot = pd.concat([plot.assign(Type="Listings"),
                              pd.DataFrame({"Year": [year], "Price (USD)": [p], "Type": ["Your estimate"]})])
            st.scatter_chart(plot, x="Year", y="Price (USD)", color="Type")
            st.download_button("Download this estimate (CSV)",
                               pd.DataFrame([{"model": bm, "year": year, "km": km, "fuel": fuel,
                                              "transmission": trans, "estimate_usd": round(p),
                                              "low": round(lo), "high": round(hi)}]).to_csv(index=False),
                               "estimate.csv")
        else:
            st.info("Choose a car on the left and press **Predict price**.")

with tab2:
    st.write("Compare up to 3 cars side by side.")
    cols = st.columns(3)
    rows = []
    for i, c in enumerate(cols):
        with c:
            m = st.selectbox("Model", sorted(data.brand_model.unique()), key=f"m{i}")
            s = data[data.brand_model == m]
            y = st.slider("Year", 1990, CURRENT_YEAR, int(s.year.median()), key=f"y{i}")
            k = st.number_input("Mileage (km)", 0, 1_000_000, int(s.mileage_km.median()), 1000, key=f"k{i}")
            f = st.selectbox("Fuel", sorted(s.fuel.unique()), key=f"f{i}")
            t = st.selectbox("Transmission", sorted(s.transmission.unique()), key=f"t{i}")
            p, lo, hi = estimate(m, y, k, f, t)
            st.metric("Estimate", f"${p:,.0f}", f"range ${lo:,.0f}–${hi:,.0f}", delta_color="off")
            rows.append({"Car": f"{m} {y}", "Price": round(p)})
    st.bar_chart(pd.DataFrame(rows), x="Car", y="Price")

with tab3:
    st.subheader("Model comparison (same 80/20 split, test set)")
    st.dataframe(bundle["results"], hide_index=True, use_container_width=True)
    st.caption("MAE = average error in USD; median % error = typical error relative to price; "
               "R² = share of price variation explained (1 = perfect). The model predicts log(price).")
    st.write(f"Training data: **{len(data)}** clean listings, **{data.brand_model.nunique()}** models, "
             f"**{data.brand.nunique()}** brands.")
    st.bar_chart(data.groupby("brand").size().rename("listings"))
    st.caption("Limitations: asking prices, not final sale prices; condition (paint, accidents) is not "
               "used; some models have few listings; BYD is less balanced than other brands.")
