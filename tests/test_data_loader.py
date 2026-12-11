"""
Проверка чтения данных из файла.

Использует исходный файл проекта: проверяет, что load_data возвращает
ожидаемые столбцы, число строк и значения. Отдельно проверяет,
что при отсутствии файла программа сообщает об ошибке.
"""

import pytest
import pandas as pd
from src.data_loader import load_data
from src.config import DATA_PATH, REQUIRED_COLS, NUMERIC_COLS, ALLOWED_LABELS

def test_load_real_dataset():
    df = load_data(DATA_PATH)
    
    expected_columns = [
        "timestamp", "device_id", "location", "crop_type", "season", 
        "temperature", "humidity", "rainfall", "soil_moisture", "soil_ph", 
        "light_intensity", "fertilizer_used", "irrigation_needed", 
        "crop_health", "yield_estimate", "pest_risk", "anomaly_flag"
    ]
    assert list(df.columns) == expected_columns, "Столбцы не совпадают с ожидаемыми"
    
    assert len(df) == 10000, f"Ожидалось 10 000 строк, получено {len(df)}"
    
    for col in REQUIRED_COLS:
        assert col in df.columns, f"Обязательная колонка '{col}' отсутствует"

    for col in NUMERIC_COLS:
        assert pd.api.types.is_numeric_dtype(df[col]), f"Колонка '{col}' должна быть числовой"
        assert not df[col].isnull().any(), f"В колонке '{col}' есть пропуски"
        
    unique_labels = set(df["crop_health"].unique())
    assert unique_labels.issubset(ALLOWED_LABELS), \
        f"В 'crop_health' найдены неизвестные метки: {unique_labels - ALLOWED_LABELS}"

def test_missing_file_raises(tmp_path):
    """
    Проверяет, что при отсутствии файла программа падает с понятной ошибкой.
    """
    with pytest.raises(FileNotFoundError, match="не найден"):
        load_data(tmp_path / "nope.csv")