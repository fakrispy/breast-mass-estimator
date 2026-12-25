import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Breast Mass Risk Estimator", page_icon="🩺", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

SHAPES = {1: "Round", 2: "Oval", 3: "Lobular", 4: "Irregular"}
MARGINS = {1: "Circumscribed", 2: "Microlobulated", 3: "Obscured", 4: "Ill-defined", 5: "Spiculated"}
DENSITIES = {1: "High", 2: "Iso", 3: "Low", 4: "Fat-containing"}

st.markdown(
    """
    <style>
    [data-testid^="stBaseButton"] {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    [data-testid^="stBaseButton"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
    }
    [data-testid^="stBaseButton"]:active {
        transform: translateY(0);
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.15);
    }
    .credit {
        position: fixed;
        bottom: 12px;
        right: 16px;
        font-size: 0.8rem;
        color: #6b7280;
        z-index: 1000;
    }
    </style>
    <div class="credit">Made by Aryan Tiwari</div>
    """,
    unsafe_allow_html=True,
)

st.title("Breast mass risk estimator")
st.caption("A machine learning demo trained on 831 mammogram findings.")
st.warning("Learning project only. Not a medical tool. Talk to a doctor about any lump.")

with st.form("mass_form", border=True):
    st.subheader("Mass details")
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=50)
        shape = st.selectbox("Shape", list(SHAPES), format_func=SHAPES.get)
    with right:
        margin = st.selectbox("Margin", list(MARGINS), format_func=MARGINS.get)
        density = st.selectbox("Density", list(DENSITIES), format_func=DENSITIES.get)
    submitted = st.form_submit_button("Estimate risk", type="primary", width="stretch")

if submitted:
    mass = pd.DataFrame([[age, shape, margin, density]],
                        columns=["age", "shape", "margin", "density"])
    chance = model.predict_proba(mass)[0, 1]

    st.metric("Estimated chance of cancer", f"{chance:.0%}", border=True)
    st.progress(float(chance))

    if chance < 0.2:
        st.success("The model rates this as lower risk.")
    elif chance < 0.5:
        st.info("The model rates this as moderate risk.")
    else:
        st.error("The model rates this as higher risk.")

with st.expander("About this model"):
    st.write(
        "Logistic regression trained on the UCI Mammographic Mass dataset "
        "(one clinic in Germany, early 2000s). In 5-fold cross-validation it was "
        "right about 80% of the time and caught about 85% of cancers."
    )