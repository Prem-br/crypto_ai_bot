import streamlit as st
import ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
import datetime as dt

st.set_page_config(page_title="AI Crypto Market Intelligence", layout="wide")

# --- HEADER ---
st.title("🚀 AI Crypto Market Intelligence Bot")
st.caption("Real-time market surveillance powered by AI")

# --- USER INPUT ---
exchange = ccxt.binance()
coin = st.text_input("Enter Coin Symbol (e.g., BTC/USDT):", "BTC/USDT").upper()

# --- DATA FETCH ---
try:
    ohlcv = exchange.fetch_ohlcv(coin, timeframe='1h', limit=200)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
except Exception as e:
    st.error(f"Error fetching data: {e}")
    st.stop()

# --- AI ANOMALY DETECTION ---
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df[['close', 'volume']])

model = IsolationForest(contamination=0.05, random_state=42)
df['anomaly'] = model.fit_predict(df_scaled)
df['anomaly'] = df['anomaly'].apply(lambda x: 'Pump/Dump' if x == -1 else 'Normal')

# --- ANALYSIS ---
abnormal = df[df['anomaly'] == 'Pump/Dump']
prob = round(len(abnormal) / len(df) * 100, 2)

# --- DISPLAY ---
col1, col2 = st.columns(2)
with col1:
    st.metric("Current Price", f"${df['close'].iloc[-1]:,.2f}")
    st.metric("Abnormal Activity Probability", f"{prob}%")
    st.metric("Total Events Detected", len(abnormal))

with col2:
    st.line_chart(df.set_index('timestamp')[['close', 'volume']])

# --- TABLE ---
st.subheader("🔍 Detected Market Events")
st.dataframe(abnormal.tail(10))

# --- SUMMARY ---
if prob > 10:
    st.warning("⚠️ Market anomaly detected! Potential pump/dump pattern forming.")
else:
    st.success("✅ Market looks stable.")

st.caption("Built with Streamlit + ccxt + AI | Powered by Open Source Intelligence")
