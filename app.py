import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Set up webpage configuration
st.set_page_config(page_title="Flood Prediction AI", page_icon="🌊", layout="centered")

st.title("🌊 Flood Prediction Machine Learning Dashboard")
st.write("This application uses a Random Forest Classifier to predict the likelihood of a flood based on environmental metrics.")

# 1. Load data and train model behind the scenes
@st.cache_data
def train_model():
    df = pd.read_csv('data.csv')
    X = df[['Rainfall_mm', 'River_Level_m', 'Humidity_Pct']]
    y = df['Flood_Occurred']
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model

model = train_model()

# 2. Web Interface Sidebar for user input
st.sidebar.header("Input Environmental Parameters")
rainfall = st.sidebar.slider("Rainfall (mm)", min_value=0, max_value=300, value=100, step=5)
river_level = st.sidebar.slider("River Level (meters)", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
humidity = st.sidebar.slider("Humidity (%)", min_value=0, max_value=100, value=70, step=1)

# 3. Predict button and output display
if st.button("Analyze Flood Risk"):
    user_data = [[rainfall, river_level, humidity]]
    prediction = model.predict(user_data)
    
    st.subheader("Analysis Result:")
    if prediction[0] == 1:
        st.error("⚠️ HIGH RISK: The model predicts a high probability of a flood event under these conditions!")
    else:
        st.success("✅ SAFE: Weather parameters indicate normal conditions. No flood expected.")

# Display training data summary if the user wants to see it
if st.checkbox("Show historical dataset training summary"):
    st.dataframe(pd.read_csv('data.csv'))