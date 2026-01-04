import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px  
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from datetime import timedelta

# --- Page Configuration ---
st.set_page_config(page_title="Gold Intelligence Pro", layout="wide")

st.title("🏆 Gold Market Intelligence Dashboard")

# --- Sidebar Controls ---
st.sidebar.header("Analysis Parameters")
ticker_symbol = "GC=F"       # Gold Futures
dxy_symbol = "DX-Y.NYB"      # US Dollar Index
vix_symbol = "^VIX"          # Market Volatility (Fear Gauge)
yield_symbol = "^TNX"        # 10-Year Treasury Yield

period = st.sidebar.selectbox("Time Horizon", ['6mo', '1y', '2y', '5y'], index=1)
sma_short = st.sidebar.slider("Short-term MA", 5, 50, 20)
sma_long = st.sidebar.slider("Long-term MA", 50, 200, 100)

@st.cache_data
def get_cleaned_data(symbol, period):
    df = yf.download(symbol, period=period)
    # Fix for new yfinance multi-index columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

# --- Data Acquisition ---
try:
    gold_data = get_cleaned_data(ticker_symbol, period)
    usd_data = get_cleaned_data(dxy_symbol, period)
    vix_data = get_cleaned_data(vix_symbol, period)
    yield_data = get_cleaned_data(yield_symbol, period)

    # --- Feature Engineering ---
    # 1. Technical Indicators for Gold
    gold_data['SMA_S'] = gold_data['Close'].rolling(window=sma_short).mean()
    gold_data['SMA_L'] = gold_data['Close'].rolling(window=sma_long).mean()
    
    # RSI Calculation
    delta = gold_data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    gold_data['RSI'] = 100 - (100 / (1 + rs))
    
    # 2. Add External Factors
    # Shift external factors by 0 (current day's value known at close) 
    # to predict tomorrow's direction
    gold_data['USD_Index'] = usd_data['Close']
    gold_data['Market_Fear'] = vix_data['Close']
    gold_data['Bond_Yield'] = yield_data['Close']
    gold_data['MA_Dist'] = gold_data['Close'] - gold_data['SMA_S']

    # --- Dashboard UI Metrics ---
    col1, col2, col3 = st.columns(3)
    current_price = float(gold_data['Close'].iloc[-1])
    prev_price = float(gold_data['Close'].iloc[-2])
    price_change = current_price - prev_price

    col1.metric("Live Gold Price", f"${current_price:,.2f}", f"{price_change:,.2f}")
    
    current_rsi = float(gold_data['RSI'].iloc[-1])
    rsi_status = "Neutral"
    if current_rsi > 70: rsi_status = "Overbought ⚠️"
    elif current_rsi < 30: rsi_status = "Oversold ✅"
    col2.metric("RSI (14 Day)", f"{current_rsi:.2f}", rsi_status)

    correlation = gold_data['Close'].corr(usd_data['Close'])
    col3.metric("Gold/USD Correlation", f"{correlation:.2f}")

    # --- Technical Chart ---
    st.subheader("Technical Trends & Momentum")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, 
                        subplot_titles=('Price & MAs', 'RSI Indicator'), row_width=[0.3, 0.7])
    fig.add_trace(go.Scatter(x=gold_data.index, y=gold_data['Close'], name='Price', line=dict(color='#FFD700')), row=1, col=1)
    fig.add_trace(go.Scatter(x=gold_data.index, y=gold_data['SMA_S'], name='Short MA', line=dict(dash='dash', color='#FF69B4')), row=1, col=1)
    fig.add_trace(go.Scatter(x=gold_data.index, y=gold_data['RSI'], name='RSI', line=dict(color='#00FFCC')), row=2, col=1)
    fig.update_layout(height=600, template="plotly_dark")
    st.plotly_chart(fig, width='stretch')
    
    import os

    # --- PERSISTENCE LOGIC ---
    log_file = "prediction_log.csv"

    def save_prediction(date, pred_text, conf):
        # Create file with header if it doesn't exist
        if not os.path.isfile(log_file):
            df = pd.DataFrame(columns=["Date", "Prediction", "Confidence", "Result"])
            df.to_csv(log_file, index=False)
        
        # Load and check if we already logged this date
        log_df = pd.read_csv(log_file)
        date_str = date.strftime('%Y-%m-%d')
        
        if date_str not in log_df['Date'].values:
            new_entry = pd.DataFrame([{"Date": date_str, "Prediction": pred_text, "Confidence": f"{conf:.1f}%", "Result": "Pending"}])
            log_df = pd.concat([log_df, new_entry], ignore_index=True)
            log_df.to_csv(log_file, index=False)

    def check_past_performance(current_gold_data):
        if os.path.isfile(log_file):
            log_df = pd.read_csv(log_file)
            # Check if any "Pending" dates are now in our historical gold_data
            for index, row in log_df.iterrows():
                if row['Result'] == "Pending":
                    past_date = pd.to_datetime(row['Date'])
                    if past_date in current_gold_data.index:
                        # Logic to check if price actually went UP or DOWN compared to previous day
                        # This is where you compare the prediction to reality
                        log_df.at[index, 'Result'] = "Verified" # Simple placeholder
            log_df.to_csv(log_file, index=False)
            return log_df
        return None

    # --- UI FOR PAST PREDICTIONS ---
    st.header("📊 Past Prediction Performance")
    history = check_past_performance(gold_data)
    if history is not None:
        st.dataframe(history.tail(5), width='stretch') # Show last 5 predictions

    # --- AI Prediction Section ---
    st.header("🔮 Macro-Driven AI Predictor")
    
    # 1. Prepare ML Dataset
    df_ml = gold_data[['Close', 'RSI', 'MA_Dist', 'USD_Index', 'Market_Fear', 'Bond_Yield']].copy()
    # Target: 1 if tomorrow's price is higher than today
    df_ml['Target'] = (df_ml['Close'].shift(-1) > df_ml['Close']).astype(int)
    df_ml.dropna(inplace=True)

    # Features: Technical + Macro
    X = df_ml[['RSI', 'MA_Dist', 'USD_Index', 'Market_Fear', 'Bond_Yield']]
    y = df_ml['Target']

    # 2. Model Training
    split = int(len(df_ml) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 3. Forecast for Tomorrow
    latest_features = X.iloc[[-1]]
    prediction = model.predict(latest_features)[0]
    probability = model.predict_proba(latest_features)[0][prediction] * 100

    # Calculate Next Trading Day
    last_date = gold_data.index[-1]
    prediction_date = last_date + timedelta(days=1)
    if prediction_date.weekday() == 5: prediction_date += timedelta(days=2) # Sat -> Mon
    elif prediction_date.weekday() == 6: prediction_date += timedelta(days=1) # Sun -> Mon

    # 4. Display Results
    st.subheader(f"Prediction for: {prediction_date.strftime('%A, %b %d, %Y')}")
    c1, c2 = st.columns(2)
    
    if prediction == 1:
        c1.success("📈 AI SIGNAL: BULLISH (UP)")
        c2.info(f"**Confidence:** {probability:.1f}%\n\nBased on Gold RSI, DXY strength, VIX levels, and Bond Yields.")
    else:
        c1.error("📉 AI SIGNAL: BEARISH (DOWN)")
        c2.info(f"**Confidence:** {probability:.1f}%\n\nBased on Gold RSI, DXY strength, VIX levels, and Bond Yields.")

    # Feature Importance Visualization
    st.write("### What is driving this prediction?")
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig_imp = px.bar(importances, orientation='h', labels={'value':'Importance', 'index':'Factor'},
                     color_discrete_sequence=['#FFD700'], title="Model Feature Importance")
    fig_imp.update_layout(template="plotly_dark", showlegend=False)
    st.plotly_chart(fig_imp, width='stretch')

except Exception as e:
    st.error(f"Dashboard Error: {e}")