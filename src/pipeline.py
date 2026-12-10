# src/pipeline.py
from src.data_loader import load_data, validate_schema
from src.preprocessing import clean_data, build_preprocessor
from src.split import split_data
from src.model import train_model
from src.metrics import compute_metrics

def run_pipeline(path, **model_params) -> dict:
    df = load_data(path)
    validate_schema(df)
    df = clean_data(df)

    X_train, X_test, y_train, y_test = split_data(df)

    prep = build_preprocessor(scale=False)
    X_train_p = prep.fit_transform(X_train)
    X_test_p = prep.transform(X_test)

    model = train_model(X_train_p, y_train, **model_params)
    y_pred = model.predict(X_test_p)

    return {
        "y_true": y_test,
        "y_pred": y_pred,
        "metrics": compute_metrics(y_test, y_pred),
        "model": model,
        "preprocessor": prep,
    }