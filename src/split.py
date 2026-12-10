# src/split.py
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import TARGET_COL, TEST_SIZE, RANDOM_STATE

def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )