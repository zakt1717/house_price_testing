
def validate_property(data):
    if (data["net_sqm"] < 20).any():
        raise ValueError("Net area must be at least 20 sqm.")

    if (data["net_sqm"] > 500).any():
        raise ValueError("Net area cannot exceed 500 sqm.")

    if (data["gross_sqm"] < 20).any():
        raise ValueError("Gross area must be at least 20 sqm.")

    if (data["gross_sqm"] > 600).any():
        raise ValueError("Gross area cannot exceed 600 sqm.")

    if (data["rooms"] < 0).any():
        raise ValueError("Room count cannot be negative.")

    if (data["building_age"] < 0).any():
        raise ValueError("Building age cannot be negative.")

    return data
