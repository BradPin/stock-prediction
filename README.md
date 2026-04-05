# 📈 Stock Prediction with 1D CNN

A machine learning project that predicts Taiwan stock market trends and generates buy/hold/sell trading decisions using **1D Convolutional Neural Networks (CNN)** built with Keras/TensorFlow.

## Overview

This project explores the use of deep learning for stock market prediction on the **Taiwan Stock Exchange (TWSE)**. It supports two prediction modes:

- **Trend Model** — Predicts the price movement ratio for the next 30 trading days (regression).
- **Decision Model** — Outputs a buy/hold/sell probability distribution (classification), trained across multiple stocks simultaneously.

The system includes a full pipeline: data acquisition, feature engineering, model training, and backtesting with simulated portfolio management.

## Features

- 📥 **Automated Data Pipeline** — Downloads historical data from Yahoo Finance via `yfinance`
- 📊 **Feature Engineering** — Computes daily price ratios, KD stochastic indicators (RSV/K/D), and normalizes price & volume data
- 🧠 **1D CNN Architecture** — Lightweight convolutional network with configurable depth for time-series classification/regression
- 🔁 **Batch Training** — `ModelBuilder` trains models across 30 stocks in a single run
- 📈 **Backtesting Engine** — Simulates trading with a virtual portfolio, calculates profit, idle rate, and compares against buy-and-hold baseline
- 🧪 **Multiple Decision Algorithms** — 4 iterative versions of trading decision logic with evolving sophistication

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        stock.py (Entry Point)                   │
│                  Orchestrates training & evaluation              │
└──────────────┬──────────────────────────────┬───────────────────┘
               │                              │
    ┌──────────▼──────────┐       ┌───────────▼───────────┐
    │   model_builder.py  │       │  performance_test.py  │
    │  Batch model train  │       │   Backtesting engine  │
    └──────────┬──────────┘       └───────────┬───────────┘
               │                              │
    ┌──────────▼──────────┐       ┌───────────▼───────────┐
    │     models.py       │       │      utils.py         │
    │  CNN model (Keras)  │       │  Decision algorithms  │
    └──────────┬──────────┘       └───────────────────────┘
               │
    ┌──────────▼──────────┐
    │   data_manager.py   │
    │ Data download, feat │
    │ engineering, norm.  │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  model_settings.py  │
    │  Hyperparameters &  │
    │  stock ID lists     │
    └─────────────────────┘
```

## Model Details

### Input Features (8 channels)
| Feature | Description |
|---------|-------------|
| `High-R` | Daily high price ratio (normalized) |
| `Low-R` | Daily low price ratio (normalized) |
| `Open-R` | Daily open price ratio (normalized) |
| `Close-R` | Daily close price ratio (normalized) |
| `Adj Close-R` | Adjusted close price ratio (normalized) |
| `K` | KD indicator — K value |
| `D` | KD indicator — D value |
| `Volume` | Trading volume (min-max normalized) |

### Network Architecture

**Decision Model (Classification):**
```
Conv1D(16, 3) → Conv1D(16, 3) → MaxPool(2) →
Conv1D(16, 3) → Conv1D(16, 3) → Flatten →
Dense(300, ReLU) → Dense(300, ReLU) → Dense(3, Softmax)

Loss: Categorical Cross-Entropy | Optimizer: Adamax
```

**Trend Model (Regression):**
```
Conv1D(16, 5) → MaxPool(2) →
Conv1D(32, 5) → Conv1D(32, 5, ReLU) → MaxPool(2) →
Conv1D(64, 5) → Conv1D(64, 5, ReLU) → Flatten →
Dense(300) → Dense(300, ReLU) → Dense(30)

Loss: MSE | Optimizer: Adamax
```

### Training Configuration
| Parameter | Value |
|-----------|-------|
| Training period | 2006-01-01 to 2020-12-31 |
| Evaluation period | 2021-01-01 to present |
| Input window | 60 trading days |
| Prediction horizon | 30 trading days |
| Batch size | 50 |
| Epochs | 50 |
| Number of stocks | 30 (TWSE) |

## Backtesting Results

The backtesting engine simulates trading with an initial deposit of $100,000 TWD and evaluates four strategies:

| Strategy | Description |
|----------|-------------|
| **PRED** | Model prediction on evaluation period |
| **REVR** | Reverse of model prediction (sanity check) |
| **EVAL** | Model prediction on training period (overfit check) |
| **DVAL** | KD indicator baseline strategy |

Sample results from the 30-stock evaluation show the model achieves positive overall profit, with individual stock performance varying based on market conditions.

> ⚠️ **Disclaimer**: This project is for educational and research purposes only. It is not financial advice. Past performance does not guarantee future results.

## Stock Universe

The model is trained and evaluated on 30 Taiwan-listed stocks across sectors:

<details>
<summary>Click to expand stock list</summary>

| Stock ID | Sector |
|----------|--------|
| 2330.TW (TSMC) | Semiconductor |
| 3034.TW | Semiconductor |
| 2454.TW (MediaTek) | Semiconductor |
| 2317.TW (Hon Hai) | Electronics |
| 2303.TW (UMC) | Semiconductor |
| 2376.TW | Electronics |
| 2353.TW | Electronics |
| 2383.TW | Electronics |
| 2379.TW | Electronics |
| 3037.TW | Electronics |
| 3008.TW | Electronics |
| 3481.TW | Electronics |
| 3105.TWO | Electronics |
| 3035.TW | Electronics |
| 8046.TW | Electronics |
| 6213.TW | Electronics |
| 6533.TW | Electronics |
| 2345.TW | Electronics |
| 5471.TW | Electronics |
| 3324.TWO | Electronics |
| 2603.TW | Shipping |
| 2609.TW | Shipping |
| 2610.TW | Shipping |
| 2618.TW | Transportation |
| 2412.TW | Telecom |
| 2881.TW | Financial |
| 2884.TW | Financial |
| 5880.TW | Financial |
| 8454.TW | Retail |
| 1477.TW | Textile |
| 6230.TW | Biotech |

</details>

## Getting Started

### Prerequisites

- Python 3.7+
- TensorFlow / Keras
- Internet connection (for downloading stock data)

### Installation

```bash
git clone https://github.com/BradPin/stock-prediction.git
cd stock_prediction
pip install -r requirements.txt
```

### Usage

**Run the full pipeline** (train all models + backtest):
```bash
python stock.py
```

**Train models only:**
```bash
python model_builder.py
```

**Run backtesting only** (requires trained models in `model/`):
```bash
python performance_test.py
```

### Configuration

Edit `model_settings.py` to customize:
- Training/evaluation date ranges
- Input window length and prediction horizon
- Stock ID lists
- Model type (`'Trend'` or `'Decision'`)
- Mix training mode (train one unified model across all stocks)

## Project Structure

```
stock_prediction/
├── stock.py               # Main entry point
├── data_manager.py        # Data download & feature engineering
├── model_builder.py       # Batch model training
├── model_settings.py      # Hyperparameters & configuration
├── models.py              # CNN model definitions (Keras)
├── utils.py               # Trading decision algorithms
├── performance_test.py    # Backtesting & portfolio simulation
├── requirements.txt       # Python dependencies
├── model/                 # Trained model files (git-ignored)
└── result/                # Experiment logs & results
```

## Tech Stack

- **Python 3** — Core language
- **TensorFlow / Keras** — Deep learning framework
- **yfinance** — Yahoo Finance data API
- **NumPy** — Numerical computing
- **Matplotlib** — Visualization
- **pandas / pandas-datareader** — Data manipulation

## License

This project is open source and available under the [MIT License](LICENSE).
