"""
Проверка состава столбцов и значений.

Подготовлены некорректные данные: удалён обязательный столбец
и указано недопустимое значение (текст в числовом столбце,
неизвестная метка класса).
"""
import pytest
from src.data_loader import validate_schema

def test_missing_column(sample_df):
    bad = sample_df.drop(columns=["crop_health"])
    with pytest.raises(ValueError, match="crop_health"):
        validate_schema(bad)

def test_text_in_numeric_column(sample_df):
    bad = sample_df.copy()
    bad["soil_moisture"] = bad["soil_moisture"].astype(object)
    bad.loc[0, "soil_moisture"] = "abc"
    with pytest.raises(ValueError, match="soil_moisture"):
        validate_schema(bad)

def test_unknown_label(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "crop_health"] = "Dead"
    with pytest.raises(ValueError, match="crop_health"):
        validate_schema(bad)