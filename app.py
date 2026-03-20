import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.express as px

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("sales_model.pkl")

st.set_page_config(
    page_title="Retail Sales Forecast",
    layout="wide"
)

# -----------------------------
# Title
# -----------------------------
st.title("📊 Retail Store Sales Forecast Dashboard")

st.write(
"""
This dashboard predicts **daily store sales** using a trained **Machine Learning model**.
Adjust the inputs in the sidebar to see how sales predictions change.
"""
)

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Store Inputs")

CompetitionDistance = st.sidebar.slider("Competition Distance",0,2000,500)

Store = st.sidebar.number_input("Store ID",1,1115,5)

Customers = st.sidebar.slider("Customers",0,2000,500)

CompetitionOpenSinceYear = st.sidebar.number_input("Competition Open Year",1990,2025,2010)

CompetitionOpenSinceMonth = st.sidebar.slider("Competition Open Month",1,12,3)

StoreType = st.sidebar.selectbox("Store Type",[0,1,2,3])

Promo2SinceWeek = st.sidebar.slider("Promo2 Since Week",1,52,10)

month = st.sidebar.selectbox("Month",list(range(1,13)))

Assortment = st.sidebar.selectbox("Assortment",[0,1,2])

day = st.sidebar.slider("Day of Month",1,31,15)

DayOfWeek = st.sidebar.selectbox("Day of Week",[1,2,3,4,5,6,7])

Promo = st.sidebar.selectbox("Promotion Running",[0,1])

# -----------------------------
# Feature Vector
# -----------------------------
features = np.array([[
CompetitionDistance,
Store,
Customers,
CompetitionOpenSinceYear,
CompetitionOpenSinceMonth,
StoreType,
Promo2SinceWeek,
month,
Assortment,
day,
DayOfWeek,
Promo
]])

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(features)[0]

# -----------------------------
# Sales Quality Label
# -----------------------------
if prediction > 9000:
    label = "🔥 Excellent Sales Expected"
elif prediction > 6500:
    label = "✅ Good Sales Expected"
elif prediction > 4000:
    label = "⚠️ Average Sales Expected"
else:
    label = "❗ Low Sales Expected"

# -----------------------------
# KPI Section
# -----------------------------
col1,col2 = st.columns(2)

col1.metric("Predicted Daily Sales",f"₹ {int(prediction)}")

col2.info(label)

# -----------------------------
# Input Summary
# -----------------------------
st.subheader("📋 Input Summary")

data = {
"Feature":[
"CompetitionDistance","Store","Customers",
"CompetitionOpenSinceYear","CompetitionOpenSinceMonth",
"StoreType","Promo2SinceWeek","Month",
"Assortment","Day","DayOfWeek","Promo"
],
"Value":[
CompetitionDistance,Store,Customers,
CompetitionOpenSinceYear,CompetitionOpenSinceMonth,
StoreType,Promo2SinceWeek,month,
Assortment,day,DayOfWeek,Promo
]
}

df = pd.DataFrame(data)

st.dataframe(df,use_container_width=True)

# -----------------------------
# Feature Visualization
# -----------------------------
st.subheader("📊 Feature Overview")

fig = px.bar(
df,
x="Feature",
y="Value",
color="Feature"
)

st.plotly_chart(fig,use_container_width=True)

# -----------------------------
# Feature Importance
# -----------------------------
st.subheader("🔎 Model Feature Importance")

feature_names = [
"CompetitionDistance","Store","Customers",
"CompetitionOpenSinceYear","CompetitionOpenSinceMonth",
"StoreType","Promo2SinceWeek","month",
"Assortment","day","DayOfWeek","Promo"
]

importance = model.feature_importances_

importance_df = pd.DataFrame({
"Feature":feature_names,
"Importance":importance
}).sort_values(by="Importance",ascending=False)

fig2 = px.bar(
importance_df,
x="Importance",
y="Feature",
orientation="h"
)

st.plotly_chart(fig2,use_container_width=True)

# -----------------------------
# Dynamic Scenario Simulation
# -----------------------------
st.subheader("🏪 Customer Impact on Sales")

st.write(
"Move the slider to see how customer traffic affects predicted sales."
)

sim_customers = st.slider(
"Simulated Customers",
0,2000,Customers
)

sim_features = np.array([[
CompetitionDistance,
Store,
sim_customers,
CompetitionOpenSinceYear,
CompetitionOpenSinceMonth,
StoreType,
Promo2SinceWeek,
month,
Assortment,
day,
DayOfWeek,
Promo
]])

sim_prediction = model.predict(sim_features)[0]

comparison_df = pd.DataFrame({
"Scenario":["Current Customers","Simulated Customers"],
"Sales":[prediction,sim_prediction]
})

fig3 = px.bar(
comparison_df,
x="Scenario",
y="Sales",
color="Scenario",
text="Sales"
)

st.plotly_chart(fig3,use_container_width=True)

difference = sim_prediction - prediction

if difference > 0:
    st.success(f"Sales may increase by ₹{int(difference)} if customer traffic rises.")
elif difference < 0:
    st.warning(f"Sales may decrease by ₹{abs(int(difference))} if customer traffic drops.")
else:
    st.info("Customer change has minimal effect on predicted sales.")

# -----------------------------
# Explanation
# -----------------------------
st.subheader("🧠 How the Model Predicts Sales")

st.write(
"""
The prediction depends mainly on:

• Number of customers visiting the store  
• Distance from competing stores  
• Promotions and store type  
• Seasonal patterns (month & weekday)

Higher customer traffic generally increases sales.
"""
)