import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")

st.title("📊 Sales Forecasting Dashboard")

# Load data
df = pd.read_csv("train.csv")

df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Sidebar
page = st.sidebar.selectbox(
    "Select Page",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Demand Segments"
    ]
)

# -----------------------------
# PAGE 1
# -----------------------------

if page == "Sales Overview":

    st.header("Sales Overview")

    yearly = df.groupby(df['Order Date'].dt.year)['Sales'].sum()

    st.subheader("Total Sales by Year")

    st.bar_chart(yearly)

    monthly = df.resample('M', on='Order Date')['Sales'].sum()

    st.subheader("Monthly Sales Trend")

    st.line_chart(monthly)

    region = st.selectbox(
        "Region",
        df['Region'].unique()
    )

    category = st.selectbox(
        "Category",
        df['Category'].unique()
    )

    filtered = df[
        (df['Region']==region)
        &
        (df['Category']==category)
    ]

    st.dataframe(filtered.head())

# -----------------------------
# PAGE 2
# -----------------------------

elif page=="Forecast Explorer":

    st.header("Forecast Explorer")

    horizon = st.slider(
        "Forecast Horizon (Months)",
        1,
        3,
        3
    )

    st.write(f"Forecast for next {horizon} month(s)")

    st.info(
        "Display the forecast values generated from your best model (XGBoost)."
    )

# -----------------------------
# PAGE 3
# -----------------------------

elif page=="Anomaly Report":

    st.header("Anomaly Detection")

    st.write(
        "Display the anomaly chart generated in Task 5."
    )

# -----------------------------
# PAGE 4
# -----------------------------

else:

    st.header("Demand Segments")

    st.write(
        "Display the KMeans cluster chart generated in Task 6."
    )