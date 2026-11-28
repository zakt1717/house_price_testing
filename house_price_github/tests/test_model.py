
import joblib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.validation import validate_property
from src.predict import predict_price


MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "house_price_model.pkl"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture
def sample_properties():
    return pd.DataFrame([
        {
            "district": "Kadıköy", "rooms": 3, "halls": 1,
            "net_sqm": 100, "gross_sqm": 120, "building_age": 10,
            "total_floors": 5, "bathroom_count": 1,
            "building_condition": "New", "heating_type": "Natural Gas",
            "furnished": "No", "usage_status": "Vacant",
            "is_in_complex": 0
        },
        {
            "district": "Beşiktaş", "rooms": 2, "halls": 1,
            "net_sqm": 75, "gross_sqm": 90, "building_age": 5,
            "total_floors": 8, "bathroom_count": 1,
            "building_condition": "New", "heating_type": "Natural Gas",
            "furnished": "No", "usage_status": "Vacant",
            "is_in_complex": 1
        },
        {
            "district": "Esenyurt", "rooms": 3, "halls": 1,
            "net_sqm": 110, "gross_sqm": 130, "building_age": 15,
            "total_floors": 10, "bathroom_count": 2,
            "building_condition": "Used", "heating_type": "Natural Gas",
            "furnished": "No", "usage_status": "Vacant",
            "is_in_complex": 0
        }
    ])


# BASIC MODEL TESTS

def test_model_returns_predictions(model, sample_properties):
    predictions = model.predict(sample_properties)
    assert len(predictions) == len(sample_properties)


def test_predictions_are_finite(model, sample_properties):
    predictions = model.predict(sample_properties)
    assert np.isfinite(predictions).all()


def test_predictions_are_positive(model, sample_properties):
    predictions = model.predict(sample_properties)
    assert (predictions > 0).all()


# METAMORPHIC TESTS

def test_predictions_are_deterministic(model, sample_properties):
    first = model.predict(sample_properties)
    second = model.predict(sample_properties)
    np.testing.assert_allclose(first, second)


def test_batch_and_individual_predictions_match(model, sample_properties):
    batch = model.predict(sample_properties)
    individual = np.array([
        model.predict(sample_properties.iloc[[i]])[0]
        for i in range(len(sample_properties))
    ])
    np.testing.assert_allclose(batch, individual)


def test_row_order_does_not_change_predictions(model, sample_properties):
    original = model.predict(sample_properties)
    reversed_data = sample_properties.iloc[::-1]
    reversed_predictions = model.predict(reversed_data)
    np.testing.assert_allclose(original, reversed_predictions[::-1])


def test_duplicate_input_same_prediction(model, sample_properties):
    original = model.predict(sample_properties.iloc[[0]])[0]
    duplicate = model.predict(pd.concat([
        sample_properties.iloc[[0]],
        sample_properties.iloc[[0]]
    ]))[1]
    assert original == duplicate


def test_unrelated_rows_do_not_change_prediction(model, sample_properties):
    original = model.predict(sample_properties.iloc[[0]])[0]
    combined = pd.concat([sample_properties, sample_properties.iloc[[1]]])
    updated = model.predict(combined.iloc[[0]])[0]
    assert original == updated


# ROBUSTNESS TESTS

def test_small_net_area_change_does_not_cause_extreme_jump(model, sample_properties):
    data = sample_properties.iloc[[0]].copy()
    original = model.predict(data)[0]

    changed = data.copy()
    changed["net_sqm"] += 1
    updated = model.predict(changed)[0]

    assert abs(updated - original) / original < 0.30


def test_small_gross_area_change_does_not_cause_extreme_jump(model, sample_properties):
    data = sample_properties.iloc[[0]].copy()
    original = model.predict(data)[0]

    changed = data.copy()
    changed["gross_sqm"] += 1
    updated = model.predict(changed)[0]

    assert abs(updated - original) / original < 0.30


def test_model_handles_extreme_room_count(model, sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["rooms"] = 100

    prediction = model.predict(data)[0]
    assert np.isfinite(prediction)


def test_model_handles_unseen_district(model, sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["district"] = "Unknown District"

    prediction = model.predict(data)[0]
    assert np.isfinite(prediction)


def test_model_handles_missing_values(model, sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["building_age"] = np.nan
    data["heating_type"] = np.nan

    prediction = model.predict(data)[0]
    assert np.isfinite(prediction)



def test_prediction_rejects_negative_area(sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["net_sqm"] = -50

    with pytest.raises(ValueError):
        predict_price(data)


def test_prediction_rejects_zero_net_area(sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["net_sqm"] = 0

    with pytest.raises(ValueError):
        predict_price(data)


def test_prediction_rejects_negative_gross_area(sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["gross_sqm"] = -10

    with pytest.raises(ValueError):
        predict_price(data)


def test_prediction_rejects_negative_building_age(sample_properties):
    data = sample_properties.iloc[[0]].copy()
    data["building_age"] = -5

    with pytest.raises(ValueError):
        predict_price(data)
def test_prediction_returns_valid_prices(sample_properties):
    predictions = predict_price(sample_properties)

    assert len(predictions) == len(sample_properties)
    assert np.isfinite(predictions).all()
def test_negative_room_count_is_rejected(sample_properties):
    sample_properties.loc[0, "rooms"] = -1

    with pytest.raises(ValueError, match="Room count cannot be negative"):
        validate_property(sample_properties)