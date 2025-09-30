# app.py
import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_iris

@st.cache_resource
def load_model():
    data = joblib.load("model.pkl")
    return data["model"], data["features"], data["target_names"]

model, features, target_names = load_model()
iris = load_iris()
X = iris.data
min_vals = X.min(axis=0)
max_vals = X.max(axis=0)
mean_vals = X.mean(axis=0)

st.title("Iris Classifier — simple DS web app")
st.write("Move sliders and click **Predict** to classify an iris flower.")

inputs = []
for i, fname in enumerate(features):
    val = st.slider(label=fname,
                    min_value=float(min_vals[i]),
                    max_value=float(max_vals[i]),
                    value=float(mean_vals[i]))
    inputs.append(val)

if st.button("Predict"):
    arr = np.array(inputs).reshape(1, -1)
    pred = model.predict(arr)[0]
    probs = model.predict_proba(arr)[0]

    st.markdown(f"### Predicted: **{target_names[pred]}**")
    st.write("Probabilities:")
    for name, p in zip(target_names, probs):
        st.write(f"- {name}: {p:.3f}")
