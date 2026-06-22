import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
from flask import Flask, render_template, request, send_file
import datetime as dt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import os
plt.style.use("fivethirtyeight")

app = Flask(__name__)

# Load the model
model = load_model('stock_dl_model.h5')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        stock = request.form.get('stock')
        if not stock:
            stock = 'AAPL'  # Default stock

        # ── STEP 1: Download Data ─────────────────────────────────────
        start = dt.datetime(2004, 1, 1)
        end = dt.datetime.now()
        data01 = yf.download(stock, start=start, end=end)
        data01 = data01.reset_index()

        # ── STEP 2: Clean Data ────────────────────────────────────────
        cols = ['Close', 'High', 'Low', 'Open', 'Volume']
        data01[cols] = data01[cols].apply(pd.to_numeric, errors='coerce')
        data01['Date'] = pd.to_datetime(data01['Date'])

        # ── STEP 3: Descriptive Stats ─────────────────────────────────
        data_desc = data01[cols].describe()

        # ── STEP 4: Moving Averages ───────────────────────────────────
        ma_100 = data01['Close'].rolling(100).mean()
        ma_200 = data01['Close'].rolling(200).mean()

        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(data01['Date'], data01['Close'], label='Close Price', color='blue')
        ax1.plot(data01['Date'], ma_100, label='MA 100', color='orange')
        ax1.plot(data01['Date'], ma_200, label='MA 200', color='red')
        ax1.set_title("Close Price with 100 & 200 Day Moving Averages")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Price (USD)")
        ax1.legend()
        ma_chart_path = "static/ma_100_200.png"
        fig1.savefig(ma_chart_path)
        plt.close(fig1)

        # ── STEP 5: EMA Charts ────────────────────────────────────────
        ema100 = data01['Close'].ewm(span=100, adjust=False).mean()
        ema200 = data01['Close'].ewm(span=200, adjust=False).mean()

        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(data01['Date'], data01['Close'], label='Close Price', color='blue')
        ax2.plot(data01['Date'], ema100, label='EMA 100', color='orange')
        ax2.plot(data01['Date'], ema200, label='EMA 200', color='red')
        ax2.set_title("Close Price with 100 & 200 Day Exp. Moving Averages")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Price (USD)")
        ax2.legend()
        ema_chart_path = "static/ema_100_200.png"
        fig2.savefig(ema_chart_path)
        plt.close(fig2)

        # ── STEP 6: Train/Test Split ──────────────────────────────────
        data_close = data01['Close'].astype(float)
        training_size = int(len(data_close) * 0.70)
        data_training = data_close[:training_size]
        data_testing = data_close[training_size:]

        # ── STEP 7: Scale on ALL data (KEY FIX) ──────────────────────
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(data_close.values.reshape(-1, 1))  # fit on ALL data

        # ── STEP 8: Prepare Test Data ─────────────────────────────────
        past_100_days = data_training.tail(100)
        final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
        input_data = scaler.transform(final_df.values.reshape(-1, 1))

        x_test = []
        for i in range(100, len(input_data)):
            x_test.append(input_data[i-100:i, 0])

        x_test = np.array(x_test)
        x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

        # ── STEP 9: Predict & Inverse Transform ──────────────────────
        y_predicted = model.predict(x_test)
        y_predicted = scaler.inverse_transform(y_predicted)

        y_actual = data_testing.values.reshape(-1, 1)

        # ── STEP 10: Prediction Graph ─────────────────────────────────
        test_dates = data01['Date'].iloc[training_size:].reset_index(drop=True)

        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(test_dates, y_actual, label='Actual Price', color='blue', linewidth=1)
        ax3.plot(test_dates, y_predicted, label='Predicted Price', color='orange', linewidth=1)
        ax3.set_title("Actual vs Predicted Price")
        ax3.set_xlabel("Date")
        ax3.set_ylabel("Price (USD)")
        ax3.legend()
        prediction_chart_path = "static/stock_prediction.png"
        fig3.savefig(prediction_chart_path)
        plt.close(fig3)

        # ── STEP 11: Save CSV ─────────────────────────────────────────
        csv_file_path = f"static/{stock}_dataset.csv"
        data01.to_csv(csv_file_path)

        return render_template('index.html',
                               stock=stock,
                               plot_ma=ma_chart_path,
                               plot_ema=ema_chart_path,
                               plot_prediction=prediction_chart_path,
                               data_desc=data_desc.to_html(classes='table table-bordered'),
                               dataset_link=csv_file_path)

    return render_template('index.html')

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(f"static/{filename}", as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
