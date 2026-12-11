"""
Проверка предобработки.

Проверяются шаги препроцессинга: заполнение пропусков медианой
(на обучающих значениях 2, 4, 6 пропуск заменяется на 4) и сборка
ColumnTransformer через build_preprocessor — на данных с пропуском
проверяется, что результат не содержит NaN и медиана вычислена верно.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.preprocessing import build_preprocessor

def test_imputer_fills_median():
    train = pd.DataFrame({"soil_moisture": [2, 4, 6]})
    test = pd.DataFrame({"soil_moisture": [np.nan]})
    
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train)
    result = imputer.transform(test)
    
    assert result[0, 0] == 4.0

def test_build_preprocessor_pipeline():
    df = pd.DataFrame({
        "soil_moisture": [2, 4, np.nan],
        "temperature": [20, 22, 24]
    })
    
    prep = build_preprocessor(scale=False)
    prep.fit(df)
    result = prep.transform(df)
    
    assert result[2, 0] == 3.0, "Пропуск в soil_moisture должен быть заполнен медианой"
    assert not np.isnan(result).any(), "После препроцессинга не должно быть NaN"