import numpy as np
import pandas as pd

from src.config import FEATURES
from src.preprocessing import build_preprocessor


def sample_frame():
    return pd.DataFrame([{
        "age": 55, "trestbps": 130, "chol": 240, "thalach": 150, "oldpeak": 1.2,
        "sex": 1, "cp": 2, "fbs": 0, "restecg": 1, "exang": 0,
        "slope": 2, "ca": 0, "thal": 3
    }, {
        "age": 61, "trestbps": 140, "chol": 260, "thalach": 130, "oldpeak": 2.1,
        "sex": 0, "cp": 3, "fbs": 1, "restecg": 0, "exang": 1,
        "slope": 1, "ca": 1, "thal": 6
    }])[FEATURES]

def test_preprocessor_outputs_numeric_matrix():
    X = sample_frame()
    transformed = build_preprocessor().fit_transform(X)
    assert transformed.shape[0] == 2
    assert transformed.shape[1] > len(FEATURES)
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()

def test_preprocessor_handles_missing_values():
    X = sample_frame()
    X.loc[0, "chol"] = np.nan
    X.loc[1, "thal"] = np.nan
    transformed = build_preprocessor().fit_transform(X)
    arr = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert np.isfinite(arr).all()
