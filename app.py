import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.joblib")

st.title("Breast mass risk estimator")
st.warning("Learning project only. Not a medical tool. Talk to a doctor about any lump.")

age = st.number_input("Age", min_value=18, max_value=100, value=50)

shape = st.selectbox("Shape", [1, 2, 3, 4],
    format_func=lambda x: {1: "Round", 2: "Oval", 3: "Lobular", 4: "Irregular"}[x])

margin = st.selectbox("Margin", [1, 2, 3, 4, 5],
    format_func=lambda x: {1: "Circumscribed", 2: "Microlobulated", 3: "Obscured",
                           4: "Ill-defined", 5: "Spiculated"}[x])

density = st.selectbox("Density", [1, 2, 3, 4],
    format_func=lambda x: {1: "High", 2: "Iso", 3: "Low", 4: "Fat-containing"}[x])

if st.button("Estimate"):
    mass = pd.DataFrame([[age, shape, margin, density]],
                        columns=["age", "shape", "margin", "density"])
    chance = model.predict_proba(mass)[0, 1]
    st.metric("Estimated chance of cancer", f"{chance:.0%}")