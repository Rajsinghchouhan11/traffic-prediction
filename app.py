import streamlit as st
import joblib

model = joblib.load("traffic_model.pkl")

st.title("Traffic Prediction Demo 🚦")

hour = st.slider("Select Hour of Day", 0, 23)
weekday = st.selectbox("Day of Week", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
temp = st.number_input("Temperature (°C)", value=25)

weekday_num = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].index(weekday)

if st.button("Predict Traffic"):
    pred = model.predict([[hour, weekday_num, temp]])
    st.success(f"Predicted Traffic Volume: {int(pred[0])}")
