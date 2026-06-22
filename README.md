# 📈 Stock Price Prediction Web App (LSTM + Flask)

A deep learning web application that predicts stock prices using LSTM neural networks and displays interactive charts via a Flask web interface.

---

## 🚀 Demo

![Prediction Chart](static/stock_prediction.png)

---

## 📌 Features

- 📊 Candlestick chart visualization
- 📉 100 & 200 Day Moving Average (MA) charts
- 📈 100 & 200 Day Exponential Moving Average (EMA) charts
- 🤖 LSTM-based stock price prediction
- 🔮 Actual vs Predicted price comparison
- 📥 Dataset download (CSV)
- 🌐 Flask web interface — any stock symbol supported

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| TensorFlow / Keras | LSTM model training |
| Flask | Web application framework |
| yFinance | Stock data download |
| Scikit-learn | Data preprocessing (MinMaxScaler) |
| Matplotlib | Chart generation |
| Pandas / NumPy | Data manipulation |

---

## 📁 Project Structure

```
stock-price-prediction/
│
├── app.py                  # Flask web application
├── stockmain.ipynb         # Model training notebook
├── stock_dl_model.h5       # Trained LSTM model
│
├── templates/
│   └── index.html          # Frontend HTML template
│
├── static/                 # Auto-generated charts
│   ├── ma_100_200.png
│   ├── ema_100_200.png
│   ├── stock_prediction.png
│   └── AAPL_dataset.csv
│
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## ⚙️ Installation & Setup

### Step 1 — Clone the repository
```bash
git clone https://github.com/saqlainshahx01/stock-price-prediction.git
cd stock-price-prediction
```

### Step 2 — Create virtual environment
```bash
conda create -n stock_env python=3.11
conda activate stock_env
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the model (first time only)
```bash
jupyter notebook
# Open stockmain.ipynb → Run All cells
# This will generate stock_dl_model.h5
```

### Step 5 — Run Flask app
```bash
python app.py
```

### Step 6 — Open in browser
```
http://127.0.0.1:5000
```

---

## 🧠 Model Architecture

```
Input → LSTM(50) → Dropout(0.2)
     → LSTM(60) → Dropout(0.3)
     → LSTM(80) → Dropout(0.3)
     → LSTM(120) → Dropout(0.5)
     → Dense(1) → Output
```

- **Sequence Length:** 100 days lookback window
- **Train/Test Split:** 70% / 30%
- **Optimizer:** Adam
- **Loss Function:** Mean Squared Error
- **Epochs:** 50

---

## 📊 How It Works

```
1. User enters stock symbol (e.g. AAPL, GOOGL, MSFT)
2. App downloads 20+ years of historical data via yFinance
3. Data is scaled using MinMaxScaler (fit on full dataset)
4. LSTM model predicts future prices
5. Charts are generated and displayed on the webpage
6. User can download the dataset as CSV
```

---

## 🖥️ Usage

1. Open `http://127.0.0.1:5000` in browser
2. Enter any stock ticker symbol:
   - `AAPL` → Apple
   - `GOOGL` → Google
   - `MSFT` → Microsoft
   - `RELIANCE.NS` → Reliance India
   - `TCS.NS` → TCS India
3. Click **Submit**
4. View charts and download dataset

---

## 📦 Requirements

```
tensorflow==2.21.0
keras==3.14.1
flask==3.1.3
yfinance==1.4.1
scikit-learn==1.9.0
matplotlib==3.11.0
pandas==3.0.3
numpy==2.4.6
```

---

## 👨‍💻 Author

**Saqlain Shah**
- GitHub: [@saqlainshahx01](https://github.com/saqlainshahx01)
- Email: shahsaqlain622@gmail.com
- LinkedIn: [Saqlain Shah](https://linkedin.com/in/saqlainshah)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
