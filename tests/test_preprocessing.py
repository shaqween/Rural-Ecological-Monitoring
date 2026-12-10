# tests/test_preprocessing.py
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

def test_median_imputer_fills_with_train_median():
    train = pd.DataFrame({"soil_moisture": [2, 4, 6, np.nan]})
    test = pd.DataFrame({"soil_moisture": [np.nan]})
    imp = SimpleImputer(strategy="median").fit(train)
    out = imp.transform(test)
    assert out[0, 0] == 4.0