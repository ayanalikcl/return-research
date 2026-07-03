# Return-Prediction Research
A small, leak-free machine-learning study asking whether simple price-based
features predict the next day's direction for the S&P 500.

## What it does- Engineers features from PAST prices only (returns, volatility, MA ratio)- Labels strictly the NEXT day's direction (no look-ahead)- Splits chronologically (train on the past, test on the unseen future)- Trains logistic regression; scores accuracy vs a majority-class baseline

## Honest finding
At a daily horizon the edge over the baseline is ~zero. Liquid markets are
close to efficient; simple public signals are arbitraged away. The aim is
correct out-of-sample methodology, not alpha.

## Guards against fooling yourself- Features lagged so they use no future data (unit-tested)- Chronological split, never shuffled (unit-tested)- Scaler fitted on training data only (no leakage)

## Run it
```
pip install yfinance pandas numpy scikit-learn pytest
python research.py
pytest
```

## Next steps
More features (with overfitting guards), walk-forward validation,
feature-importance analysis, and turning probabilities into positions to
backtest net of costs.