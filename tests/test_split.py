# tests/test_split.py
import pandas as pd
from src.split import split_data

def test_no_overlap_and_labels_preserved():
    df = pd.DataFrame({
        "soil_moisture": range(20),
        "temperature": range(20),
        "crop_health": ["Healthy"] * 20,
    }, index=[f"id_{i}" for i in range(20)])

    X_train, X_test, y_train, y_test = split_data(df)

    assert set(X_train.index).isdisjoint(set(X_test.index))
    for idx in X_test.index:
        assert y_test.loc[idx] == df.loc[idx, "crop_health"]