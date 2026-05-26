import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------------------
# Load CSS
# ---------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------------------------------
# Load Model & Scaler
# ---------------------------------------------------
model = pickle.load(open("models/KNN_Regressor.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# ---------------------------------------------------
# Title
# ---------------------------------------------------
st.markdown(
    "<h1 class='main-title'>🎓 Student Score Prediction App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict Math Scores using KNN Regression with Hyperparameter Tuning 🚀
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------
st.sidebar.header("⚙️ KNN Hyperparameters")

n_neighbors = st.sidebar.slider("Neighbors", 1, 20, 5)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

metric = st.sidebar.selectbox(
    "Metric",
    ["minkowski", "euclidean", "manhattan"]
)

st.sidebar.success("Model Ready ✅")

# ---------------------------------------------------
# Inputs
# ---------------------------------------------------
st.subheader("📘 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    reading_score = st.number_input(
        "Reading Score",
        min_value=0,
        max_value=100,
        value=70
    )

with col2:
    writing_score = st.number_input(
        "Writing Score",
        min_value=0,
        max_value=100,
        value=75
    )

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------
if st.button("🎯 Predict Math Score"):

    input_data = np.array([[reading_score, writing_score]])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    st.markdown(
        f"""
        <div class='prediction-box'>
        📊 Predicted Math Score :
        <br><br>
        <span>{prediction[0]:.2f}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------------------------------
# Footer
# ---------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4>✨ Built using Streamlit & Scikit-Learn ✨</h4>
    </center>
    """,
    unsafe_allow_html=True
)