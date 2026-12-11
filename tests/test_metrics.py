"""
Проверка вычисления метрик.

Выбраны метрики accuracy и macro_f1. Для каждой заданы фактические
значения и прогнозы, для которых результат можно рассчитать вручную.
Проверяется, что функции из src/metrics.py возвращают ожидаемые значения.
"""
from src.metrics import compute_metrics

def test_accuracy_manual():
    """
    Accuracy для y_true=[0,1,1,0], y_pred=[0,1,0,0].
    Верных предсказаний: позиции 0, 1, 3 → 3 из 4 → 0.75.
    """
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    result = compute_metrics(y_true, y_pred)
    assert result["accuracy"] == 0.75

def test_macro_f1_manual():
    """
    Macro F1 для идеальных предсказаний = 1.0.
    Для одного класса с ошибкой — считаем вручную.

    y_true = [Critical, Healthy, Stressed]
    y_pred = [Healthy, Healthy, Stressed]

    F1 по классам:
    - Critical:  precision=0, recall=0 → F1=0
    - Healthy:   precision=1/2, recall=1/2 → F1=0.5
    - Stressed:  precision=1, recall=1 → F1=1.0
    Macro F1 = (0 + 2/3 + 1.0) / 3 = 5/9
    """
    y_true = ["Critical", "Healthy", "Stressed"]
    y_pred = ["Healthy", "Healthy", "Stressed"]
    result = compute_metrics(y_true, y_pred)
    assert abs(result["macro_f1"] - 5/9) < 1e-9

def test_balanced_accuracy_manual():
    """
    Balanced accuracy = среднее recall по классам.
    y_true = [Critical, Healthy, Stressed]
    y_pred = [Healthy, Healthy, Stressed]

    Recall:
    - Critical: 0/1 = 0
    - Healthy:  1/1 = 1.0
    - Stressed: 1/1 = 1.0
    Balanced accuracy = (0 + 1 + 1) / 3 ≈ 0.6667
    """
    y_true = ["Critical", "Healthy", "Stressed"]
    y_pred = ["Healthy", "Healthy", "Stressed"]
    result = compute_metrics(y_true, y_pred)
    assert abs(result["balanced_accuracy"] - 2/3) < 1e-9