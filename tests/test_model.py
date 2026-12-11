"""
Проверка обучения модели и прогнозирования.

Модель обучается на небольшой выборке (фикстура sample_df),
затем ей передаются несколько объектов для прогноза. Проверяется,
что все предсказанные метки принадлежат допустимым классам
(ALLOWED_LABELS), а количество предсказаний совпадает с числом объектов.
"""
import numpy as np
from src.model import train_model
from src.config import ALLOWED_LABELS, TARGET_COL, NUMERIC_COLS

def test_predictions_in_allowed_classes(sample_df):

    X_train = sample_df[NUMERIC_COLS]
    y_train = sample_df[TARGET_COL]

    model = train_model(X_train, y_train)

    X_new = sample_df[NUMERIC_COLS].head(5)
    predictions = model.predict(X_new)

    assert len(predictions) == len(X_new), \
        "Количество предсказаний не совпадает с числом объектов"

    for label in predictions:
        assert label in ALLOWED_LABELS, \
            f"Предсказана недопустимая метка: {label}"