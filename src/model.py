# src/model.py
from sklearn.tree import DecisionTreeClassifier
from src.config import RANDOM_STATE

def train_model(X_train, y_train, **params):
    default = dict(max_depth=3, min_samples_leaf=1, random_state=RANDOM_STATE)
    default.update(params)
    model = DecisionTreeClassifier(**default)
    model.fit(X_train, y_train)
    return model