# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="Quant Analytics Dashboard", layout="wide")

st.title("📈 Real-Time Quant Analytics Dashboard")

# ---------------- Sidebar ----------------
st.sidebar.header("Controls")
symbol_a = st.sidebar.selectbox("Symbol A", ["BTCUSDT", "ETHUSDT"])
symbol_b = st.sidebar.selectbox("Symbol B", ["ETHUSDT", "BTCUSDT"])
window = st.sidebar.slider("Rolling Window", 20, 200, 60)
z_alert = st.sidebar.slider("Z-Score Alert Threshold", 1.0, 3.0, 2.0)

# ---------------- Simulated Tick Data ----------------
np.random.seed(42)
n = 500
price_a = np.cumsum(np.random.normal(0, 1, n)) + 100
price_b = price_a * 0.95 + np.random.normal(0, 1, n)

df = pd.DataFrame({
    "price_a": price_a,
    "price_b": price_b
})

# ---------------- OLS Hedge Ratio ----------------
beta = np.polyfit(df["price_b"], df["price_a"], 1)[0]
df["spread"] = df["price_a"] - beta * df["price_b"]

# ---------------- Z-Score ----------------
df["zscore"] = (df["spread"] - df["spread"].rolling(window).mean()) / df["spread"].rolling(window).std()

# ---------------- ADF Test ----------------
adf_p = adfuller(df["spread"].dropna())[1]

# ---------------- Layout ----------------
col1, col2 = st.columns(2)

with col1:
    fig_price = px.line(df[["price_a", "price_b"]], title="Price Series")
    st.plotly_chart(fig_price, use_container_width=True)

with col2:
    fig_spread = px.line(df["spread"], title="Spread")
    st.plotly_chart(fig_spread, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    fig_z = px.line(df["zscore"], title="Z-Score")
    st.plotly_chart(fig_z, use_container_width=True)

with col4:
    st.metric("Hedge Ratio (β)", round(beta, 4))
    st.metric("ADF p-value", round(adf_p, 4))

    latest_z = df["zscore"].iloc[-1]
    st.metric("Latest Z-Score", round(latest_z, 2))

    if abs(latest_z) > z_alert:
        st.error("🚨 Z-Score Alert Triggered!")

# ---------------- Export ----------------
st.download_button(
    "⬇️ Download Analytics CSV",
    df.to_csv(index=False),
    file_name="quant_analytics.csv",
    mime="text/csv"
)
