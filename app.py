import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("Would this passenger have survived?")
st.write("A decision tree trained on the Titanic passenger list. Change the inputs and press Predict.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age (years)", 1, 80, 30)
    fare = st.slider("Fare paid (GBP)", 0, 300, 30)

if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Please add model.joblib next to app.py.")
        st.stop()

    try:
        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=FEATURES,
        )
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Something went wrong with these inputs. Please change them and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    if chance >= 0.5:
        st.success("The model predicts this passenger would likely survive.")
    else:
        st.warning("The model predicts this passenger would likely not survive.")

st.caption(
    "Educational example: a decision tree (max depth 4) trained on 714 Titanic passengers "
    "with about 80% test accuracy. It describes a historical dataset and is not advice."
)