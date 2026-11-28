
import joblib
from pathlib import Path
from src.validation import validate_property

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "house_price_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_price(property_data):
    validate_property(property_data)
    return model.predict(property_data)
