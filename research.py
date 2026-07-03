import yfinance as yf
import numpy as np
import pandas as pd

def make_dataset(prices):
    """Turn a price series into features (from the past) and a label (the future)."""
    ret = prices.pct_change()
    df = pd.DataFrame(index=prices.index)
    # --- FEATURES: all computed from data up to and including today --
    df["ret1"]     = ret                                  # today's return
    df["ret5"]     = prices.pct_change(5)                 # last week's return
    df["vol10"]    = ret.rolling(10).std()               # recent volatility
    df["ma_ratio"] = prices / prices.rolling(20).mean()  # price vs 20-day average
    # --- LABEL: strictly TOMORROW's direction (shift -1 = the future) --
    df["target"]   = (ret.shift(-1) > 0).astype(int)
    return df.dropna()

prices = yf.download("SPY", start="2010-01-01", end="2024-12-31")["Close"].dropna()
prices = prices.squeeze()          # make sure it's a single column
data   = make_dataset(prices)

features = ["ret1", "ret5", "vol10", "ma_ratio"]
X = data[features]
y = data["target"]

split   = int(len(data) * 0.7)      # train on the first 70% of history
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

scaler = StandardScaler().fit(X_train)              # learn scaling from TRAIN only
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression().fit(X_train_s, y_train)
pred  = model.predict(X_test_s)

acc      = accuracy_score(y_test, pred)
baseline = y_test.value_counts(normalize=True).max()  # "always predict majority class"

print(f"Out-of-sample accuracy: {acc:.3f}")
print(f"Baseline (majority):    {baseline:.3f}")
print(f"Edge over baseline:     {acc - baseline:+.3f}")