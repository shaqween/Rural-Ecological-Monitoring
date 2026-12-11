# tests/conftest.py
"""
Общие фикстуры для тестов.

- real_df / real_csv_path — исходный файл проекта (10 000 строк).
  Используется в тестах на чтение файла и полный пайплайн.
- sample_df / sample_csv — маленькая выборка (100 строк) с пропорциями
  74/20/6. Используется в тестах валидации, модели и препроцессинга,
  чтобы тесты шли быстро и не портили реальные данные.
"""
import pandas as pd
import pytest
from src.config import DATA_PATH

@pytest.fixture(scope="session")
def real_csv_path():
    return DATA_PATH

@pytest.fixture(scope="session")
def real_df(real_csv_path):
    if not real_csv_path.exists():
        pytest.fail(f"Исходный файл не найден по пути: {real_csv_path}")
    return pd.read_csv(real_csv_path)

@pytest.fixture(scope="session")
def sample_df(real_df):
    """Маленькая выборка с сохранением пропорций классов."""
    return (
        real_df
        .groupby("crop_health")
        .sample(frac=0.01, random_state=42)
        .reset_index(drop=True)
    )

@pytest.fixture(scope="session")
def sample_csv(sample_df, tmp_path_factory):
    """Сохраняет маленькую выборку в CSV для тестов, которым нужен путь."""
    p = tmp_path_factory.mktemp("data") / "sample.csv"
    sample_df.to_csv(p, index=False)
    return p