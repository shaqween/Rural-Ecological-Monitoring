# tests/test_metrics.py
from sklearn.metrics import accuracy_score

def test_accuracy_manual():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    assert accuracy_score(y_true, y_pred) == 0.75