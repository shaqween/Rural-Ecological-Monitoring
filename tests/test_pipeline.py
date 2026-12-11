"""
Проверка всего пайплайна одним тестом.

Запускает run_pipeline на небольшом корректном файле — те же функции,
что и при обычном запуске проекта. Проверяет, что пайплайн возвращает
прогнозы для всех объектов тестовой выборки и рассчитывает основную
метрику (macro_f1).
"""
import numpy as np
from src.pipeline import run_pipeline

def test_full_pipeline(sample_csv):
    # запускаем весь пайплайн на небольшом корректном файле
    result = run_pipeline(sample_csv)

    # проверяем, что вернулись все ожидаемые ключи
    assert "y_true" in result
    assert "y_pred" in result
    assert "metrics" in result
    assert "model" in result
    assert "preprocessor" in result


    assert len(result["y_pred"]) == len(result["y_true"]), \
        "Количество прогнозов не совпадает с числом тестовых объектов"

    # основная метрика рассчитана и корректна
    macro_f1 = result["metrics"]["macro_f1"]
    assert np.isfinite(macro_f1), "macro_f1 не является конечным числом"
    assert 0.0 <= macro_f1 <= 1.0, f"macro_f1 вне диапазона [0,1]: {macro_f1}"