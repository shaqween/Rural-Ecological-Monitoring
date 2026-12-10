# tests/test_model.py
from src.config import ALLOWED_LABELS
from src.model import train_model

def test_predictions_in_allowed_classes(sample_df):
    X = sample_df.drop(columns=["crop_health"])
    y = sample_df["crop_health"]
    model = train_model(X, y)
    preds = model.predict(X)
    assert set(preds).issubset(ALLOWED_LABELS)
    assert len(preds) == len(X)