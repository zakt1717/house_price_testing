
import pandas as pd
import pytest

from src.validation import validate_property


@pytest.fixture
def sample_properties():
    return pd.DataFrame([
        {
            "district": "Kadıköy",
            "rooms": 3,
            "halls": 1,
            "net_sqm": 100,
            "gross_sqm": 120,
            "building_age": 10,
            "total_floors": 5,
            "bathroom_count": 1,
            "building_condition": "New",
            "heating_type": "Natural Gas",
            "furnished": "No",
            "usage_status": "Vacant",
            "is_in_complex": 0
        },
        {
            "district": "Beşiktaş",
            "rooms": 2,
            "halls": 1,
            "net_sqm": 75,
            "gross_sqm": 90,
            "building_age": 5,
            "total_floors": 8,
            "bathroom_count": 1,
            "building_condition": "New",
            "heating_type": "Natural Gas",
            "furnished": "No",
            "usage_status": "Vacant",
            "is_in_complex": 1
        },
        {
            "district": "Esenyurt",
            "rooms": 3,
            "halls": 1,
            "net_sqm": 110,
            "gross_sqm": 130,
            "building_age": 15,
            "total_floors": 10,
            "bathroom_count": 2,
            "building_condition": "Used",
            "heating_type": "Natural Gas",
            "furnished": "No",
            "usage_status": "Vacant",
            "is_in_complex": 0
        }
    ])


def test_model_rejects_negative_area(sample_properties):
    sample_properties.loc[0, "net_sqm"] = -50

    with pytest.raises(ValueError):
        validate_property(sample_properties)


def test_minimum_net_area_is_accepted(sample_properties):
    sample_properties.loc[0, "net_sqm"] = 20
    validate_property(sample_properties)


def test_net_area_below_minimum_is_rejected(sample_properties):
    sample_properties.loc[0, "net_sqm"] = 19

    with pytest.raises(ValueError):
        validate_property(sample_properties)


def test_maximum_net_area_is_accepted(sample_properties):
    sample_properties.loc[0, "net_sqm"] = 500
    validate_property(sample_properties)


def test_net_area_above_maximum_is_rejected(sample_properties):
    sample_properties.loc[0, "net_sqm"] = 501

    with pytest.raises(ValueError):
        validate_property(sample_properties)


def test_minimum_gross_area_is_accepted(sample_properties):
    sample_properties.loc[0, "gross_sqm"] = 20
    validate_property(sample_properties)


def test_gross_area_below_minimum_is_rejected(sample_properties):
    sample_properties.loc[0, "gross_sqm"] = 19

    with pytest.raises(ValueError):
        validate_property(sample_properties)


def test_maximum_gross_area_is_accepted(sample_properties):
    sample_properties.loc[0, "gross_sqm"] = 600
    validate_property(sample_properties)


def test_gross_area_above_maximum_is_rejected(sample_properties):
    sample_properties.loc[0, "gross_sqm"] = 601

    with pytest.raises(ValueError):
        validate_property(sample_properties)
