# tests/conftest.py
import pandas as pd
import pytest

@pytest.fixture
def sample_csv(tmp_path):
    p = tmp_path / "sample.csv"
    rows = []
    
    # 75% Healthy
    for i in range(75):
        rows.append((50 + i % 10, 22 + i % 5, "Healthy"))
        
    # 20% Stressed
    for i in range(20):
        rows.append((30 + i % 5, 25 + i % 3, "Stressed"))
        
    # 5% Critical
    for i in range(5):
        rows.append((10 + i, 30 + i, "Critical"))
        
    df = pd.DataFrame(rows, columns=["soil_moisture", "temperature", "crop_health"])
    df.to_csv(p, index=False)
    return p

@pytest.fixture
def sample_df(sample_csv):
    return pd.read_csv(sample_csv)