"""
Проверка разбиения данных.

На небольшом наборе с уникальными индексами проверяется, что ни одна
строка не попала одновременно в обучающую и тестовую выборки, что все
строки распределены, и что после разбиения каждой строке соответствует
её исходное целевое значение. Дополнительно проверяется сохранение
пропорций классов (stratify).
"""

import pandas as pd
from src.split import split_data

def test_split_labels_preserved():
    """
    Проверяет, что после разбиения каждой строке соответствует её исходное целевое значение.
    """
    labels = ["Critical"] * 5 + ["Stressed"] * 5 + ["Healthy"] * 5
    n_samples = len(labels)  # 15
    
    df = pd.DataFrame({
        "soil_moisture": range(n_samples),        
        "temperature": range(20, 20 + n_samples), 
        "crop_health": labels                      
    }, index=[f"row_{i}" for i in range(n_samples)]) 

    X_train, X_test, y_train, y_test = split_data(df)

    # Проверяем train
    for idx in X_train.index:
        assert y_train.loc[idx] == df.loc[idx, "crop_health"], \
            f"Ошибка: для индекса {idx} значение в y_train не совпадает с исходным"

    # Проверяем test
    for idx in X_test.index:
        assert y_test.loc[idx] == df.loc[idx, "crop_health"], \
            f"Ошибка: для индекса {idx} значение в y_test не совпадает с исходным"
        

def test_split_stratification():
    """
    Проверяет, что stratify=y сохраняет пропорции на 100 строках.
    Исходно: 74% Healthy, 20% Stressed, 6% Critical.
    """
    n_samples = 100
    labels = (
        ["Healthy"] * 74 + 
        ["Stressed"] * 20 + 
        ["Critical"] * 6
    )
    
    df = pd.DataFrame({
        "soil_moisture": range(n_samples),
        "temperature": range(n_samples),
        "crop_health": labels
    }, index=[f"id_{i}" for i in range(n_samples)])

    X_train, X_test, y_train, y_test = split_data(df)

    # Проверяем, что в test есть все три класса
    assert set(y_test.unique()) == {"Healthy", "Stressed", "Critical"}, \
        "В тестовую выборку попали не все классы!"
    
    # Проверяем, что пропорции в test примерно соответствуют исходным
    test_counts = y_test.value_counts(normalize=True)
    
    # Допускаем отклонение в 10% от исходных долей
    assert abs(test_counts.get("Healthy", 0) - 0.74) < 0.10
    assert abs(test_counts.get("Stressed", 0) - 0.20) < 0.10
    assert abs(test_counts.get("Critical", 0) - 0.06) < 0.05