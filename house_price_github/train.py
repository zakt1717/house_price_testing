
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/istanbul_apartment_prices_2026.csv")

# Select features and target
features = [
    "district",
    "rooms",
    "halls",
    "net_sqm",
    "gross_sqm",
    "building_age",
    "total_floors",
    "bathroom_count",
    "building_condition",
    "heating_type",
    "furnished",
    "usage_status",
    "is_in_complex"
]

target = "price"

X = df[features].copy()
y = df[target].copy()

# Remove clearly invalid records for the baseline
valid = (
    (y > 0) &
    (X["net_sqm"] >= 20) &
    (X["gross_sqm"] >= 20) &
    (X["net_sqm"] <= 500) &
    (X["gross_sqm"] <= 600) &
    (y <= 1_000_000_000)
)

X = X[valid]
y = y[valid]

# Identify column types
categorical = X.select_dtypes(include=["object", "str"]).columns.tolist()
numerical = X.select_dtypes(include=["number"]).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numerical),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)
# Evaluate
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))

# Save model
import joblib
Path("results").mkdir(exist_ok=True)
joblib.dump(model, "results/house_price_model.pkl")

print("Model saved successfully.")
