import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="E-Commerce Logistics & Delivery Dashboard", layout="wide")

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join("data", "logistics_data.csv"))
    df["Month"] = pd.Categorical(df["Month"], categories=MONTH_ORDER, ordered=True)
    return df

@st.cache_resource
def train_predictor(df):
    features = [
        "Distance_km", "Package_Weight_kg", "Traffic_Index",
        "Warehouse_Dispatch_hrs", "Weather_Severity"
    ]
    model = LinearRegression()
    model.fit(df[features], df["Delivery_Time_Hrs"])
    return model, features

df = load_data()
model, feature_cols = train_predictor(df)

# Sidebar Filters
st.sidebar.header("Filter Shipments")
selected_hubs = st.sidebar.multiselect(
    "Select Hub Cities", options=sorted(df["Hub_City"].unique()), default=sorted(df["Hub_City"].unique())
)
selected_months = st.sidebar.multiselect(
    "Select Months", options=MONTH_ORDER, default=MONTH_ORDER
)

filtered_df = df[df["Hub_City"].isin(selected_hubs) & df["Month"].isin(selected_months)]

st.title("E-Commerce Delivery & Logistics Performance Dashboard")
st.markdown("End-to-end SLA analytics, hub delay diagnostics, and linear regression transit estimator.")

# KPI Metrics Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Shipments", f"{len(filtered_df):,}")
k2.metric("Avg Delivery Time", f"{filtered_df['Delivery_Time_Hrs'].mean():.1f} hrs")
on_time_pct = (filtered_df["SLA_Status"].isin(["Early", "On-Time"]).mean() * 100) if len(filtered_df) else 0.0
k3.metric("SLA Compliance (Early + On-Time)", f"{on_time_pct:.1f}%")
k4.metric("Avg Warehouse Dispatch", f"{filtered_df['Warehouse_Dispatch_hrs'].mean():.2f} hrs")

st.divider()

# Interactive Charts
col1, col2 = st.columns(2)
with col1:
    st.subheader("Average Delivery Time by Hub")
    hub_avg = filtered_df.groupby("Hub_City")["Delivery_Time_Hrs"].mean().sort_values(ascending=False)
    st.bar_chart(hub_avg)

with col2:
    st.subheader("Monthly Delivery Trend")
    month_avg = filtered_df.groupby("Month", observed=False)["Delivery_Time_Hrs"].mean()
    st.line_chart(month_avg)

# Interactive Delivery Time Predictor
st.divider()
st.subheader("Live Shipment Delivery Time Estimator")
p1, p2, p3, p4, p5 = st.columns(5)
dist_in = p1.number_input("Distance (km)", min_value=5.0, max_value=2500.0, value=350.0)
wt_in = p2.number_input("Weight (kg)", min_value=0.1, max_value=50.0, value=2.5)
traf_in = p3.slider("Traffic Index", 10, 100, 55)
disp_in = p4.number_input("Dispatch Delay (hrs)", min_value=0.5, max_value=24.0, value=3.0)
weath_in = p5.slider("Weather Severity", 0.0, 10.0, 2.0)

pred_hrs = model.predict([[dist_in, wt_in, traf_in, disp_in, weath_in]])[0]
st.success(f"Estimated Total Delivery Time: **{pred_hrs:.2f} hours**")

# Pre-generated Analysis Gallery
with st.expander("View All 12 Exported EDA & Regression Plots"):
    plot_files = sorted([f for f in os.listdir("outputs") if f.endswith(".png")])
    grid_cols = st.columns(3)
    for idx, fname in enumerate(plot_files):
        with grid_cols[idx % 3]:
            st.image(os.path.join("outputs", fname), caption=fname, use_container_width=True)