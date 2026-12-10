from pathlib import Path
import pandas as pd
from src.config import REQUIRED_COLS, NUMERIC_COLS, ALLOWED_LABELS, TARGET_COL

def load_data(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return pd.read_csv(path)

def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing}")

    for col in NUMERIC_COLS:
        try:
            pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError):
            raise ValueError(f"Недопустимое значение в столбце '{col}'")

    bad = set(df[TARGET_COL].dropna().unique()) - ALLOWED_LABELS
    if bad:
        raise ValueError(f"Неизвестные метки в '{TARGET_COL}': {bad}")