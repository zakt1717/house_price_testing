# Istanbul Apartment Price Prediction

## About the Project

This project predicts apartment prices in Istanbul using a machine learning model. I used a Random Forest Regressor from Scikit-learn.

The model uses information such as district, number of rooms, apartment size, building age and other property details.

My assigned topic is Metamorphic and Robustness Testing. I used automated tests to check whether the model behaves correctly when it receives different or unusual inputs.

## Dataset

- Original records: 24,767
- Records used after cleaning: 24,727
- Number of input features: 13
- Target: Apartment price
- Training records: 19,781
- Testing records: 4,946

The dataset was split into 80% training data and 20% testing data.

I removed `price_per_sqm` because it is calculated using the apartment price and could cause data leakage.

Missing numerical values are filled using the median, while missing categorical values are filled using the most frequent value. Categorical features are converted using OneHotEncoder.

## Model Results

After training, I evaluated the model using the test dataset.

| Metric | Result |
|---|---:|
| MAE | 2,676,163.50 TL |
| RMSE | 6,364,949.58 TL |
| R² | 0.7679 |

MAE represents the average absolute prediction error. RMSE gives more weight to larger errors. The R² score shows how well the model explains the differences in apartment prices.

## Testing

The project has 28 automated tests written using pytest. They check the model and the input validation functions.

Some things tested are:

- The model gives valid predictions.
- Repeating the same prediction gives the same result.
- Changing the order of rows does not affect the predictions.
- Batch predictions match individual predictions.
- The model can handle missing values and unseen districts.
- Small changes in apartment size do not cause very large price changes.
- Invalid property information is rejected.

The tests use two levels:

1. **Unit tests:** Testing the input validation functions directly.
2. **Model and integration tests:** Testing the prediction process and how validation works together with the model.

### Testing Techniques

I used two test design techniques:

- **Boundary Value Analysis:** Testing apartment areas at and around the minimum and maximum allowed limits.
- **Equivalence Partitioning:** Dividing inputs into valid and invalid groups and checking how each group is handled.

### Metamorphic Testing

Metamorphic testing checks whether the relationship between inputs and outputs stays consistent when the input changes.

Examples from the project:

- The same property should always produce the same prediction.
- Changing the order of properties should not change their corresponding predictions.
- Predicting properties together should give the same results as predicting them separately.
- Adding unrelated properties should not change existing predictions.

### Robustness Testing

Robustness testing checks how the model handles unusual or incomplete inputs.

The project includes tests for:

- Missing feature values.
- Districts that were not present during training.
- Very large room counts.
- Small changes in apartment area.
- Invalid apartment sizes and negative values.

## Test Results

All 28 automated tests pass successfully.

The `src` package has 100% code coverage.

The tests are divided between `test_model.py` and `test_validation.py`.

## Limitations

The model is trained using one apartment dataset, so its predictions may not represent every property in Istanbul accurately. Property prices can also change over time depending on the market and location.

The robustness tests check selected input conditions, but they cannot guarantee that every possible input will produce an accurate prediction.

## Installation

Python 3.12 is recommended.

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

For the coverage report, install pytest-cov if it is not already included:

```bash
python -m pip install pytest-cov
```

## Training the Model

To train the model again, run:

```bash
python train.py
```

This trains the model, prints the evaluation results and saves it in:

`results/house_price_model.pkl`

## Running the Tests

To run all tests:

```bash
python -m pytest tests/ -q
```

To run the tests with a coverage report:

```bash
python -m pytest tests/ --cov=src --cov-report=term
```

## Project Structure

```text
house_price_testing/
├── data/
│   └── istanbul_apartment_prices_2026.csv
├── notebooks/
│   └── exploration.ipynb
├── results/
│   └── house_price_model.pkl
├── src/
│   ├── validation.py
│   └── predict.py
├── tests/
│   ├── test_model.py
│   └── test_validation.py
├── train.py
├── requirements.txt
└── README.md
```