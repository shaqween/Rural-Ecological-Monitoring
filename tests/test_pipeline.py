# tests/test_pipeline.py
import numpy as np
from src.pipeline import run_pipeline

def test_full_pipeline(sample_csv):
    result = run_pipeline(sample_csv)
    assert len(result["y_pred"]) == len(result["y_true"])
    assert np.isfinite(result["metrics"]["macro_f1"])