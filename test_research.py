import numpy as np, pandas as pd
from research import make_dataset

def test_features_never_use_the_future():
    """Changing a FUTURE price must not alter an earlier row's features."""
    prices  = pd.Series(np.linspace(100, 120, 60))
    base    = make_dataset(prices)
    changed = prices.copy(); changed.iloc[-1] = 999      # tamper with the last day
    after   = make_dataset(changed)
    row = 30                                             # an early, safe row
    for col in ["ret1", "ret5", "vol10", "ma_ratio"]:
        assert base[col].iloc[row] == after[col].iloc[row]

def test_split_is_chronological():
    """The test period must come strictly AFTER the training period."""
    data  = make_dataset(pd.Series(np.linspace(100, 200, 200)))
    split = int(len(data) * 0.7)
    assert data.index[:split].max() < data.index[split:].min()