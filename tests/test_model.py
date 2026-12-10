import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import FEATURES
from src.preprocessing import build_preprocessor


def make_tiny_data():
    rows = []
    for i in range(30):
        rows.append({
            "age": 40 + i, "trestbps": 110 + i, "chol": 180 + 2*i,
            "thalach": 180 - i, "oldpeak": i/20,
            "sex": i % 2, "cp": 1 + i % 4, "fbs": i % 2,
            "restecg": i % 3, "exang": i % 2, "slope": 1 + i % 3,
            "ca": i % 4, "thal": [3, 6, 7][i % 3]
        })
    X = pd.DataFrame(rows)[FEATURES]
    y = np.array([0, 1] * 15)
    return X, y

def test_pipeline_fit_predict_and_probability():
    X, y = make_tiny_data()
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    pipe.fit(X, y)
    assert pipe.predict(X[:3]).shape == (3,)
    probabilities = pipe.predict_proba(X[:3])
    assert probabilities.shape == (3, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
