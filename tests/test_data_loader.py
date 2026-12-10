# tests/test_data_loader.py
import pytest
from src.data_loader import load_data

def test_load_columns_and_rows(sample_csv):
    df = load_data(sample_csv)
    assert list(df.columns) == ["soil_moisture", "temperature", "crop_health"]
    assert len(df) == 100
    assert df.loc[0, "crop_health"] == "Healthy"

def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="не найден"):
        load_data(tmp_path / "nope.csv")