import joblib
import os

def test_model_exists():
    assert os.path.exists("model/calibrated_model.pkl")

def test_model_load():
    model = joblib.load("model/calibrated_model.pkl")
    assert model is not None