# Istanbul Apartment Price Prediction

A machine learning project that predicts apartment prices in Istanbul using Random Forest Regression (Scikit-learn), with automated tests focused on **Metamorphic and Robustness Testing**.

## TL;DR - How to Run

You need Python 3.12 installed.

**1. Go to the project folder**

```bash
cd house_price_github
```

**2. Install the required packages**

```bash
python -m pip install -r requirements.txt
```

**3. Train the model**

```bash
python train.py
```

This trains the model, displays the evaluation results and creates the saved model at `results/house_price_model.pkl`. Run this step before the tests.

**4. Run all automated tests**

```bash
python -m pytest tests/ -q
```

Expected result: all 28 tests pass.

**5. Check code coverage**

```bash
python -m pip install pytest-cov
python -m pytest tests/ --cov=src --cov-report=term
```

Expected result: the `src` package has 100% code coverage.

> All commands must be run from inside the `house_price_github` folder.

---

## About the Project

This project predicts apartment prices in Istanbul using a machine learning model. I used Random Forest Regression from Scikit-learn.

The model uses information such as district, number of rooms, size, building age and other property details.

My assigned topic is Metamorphic and Robustness Testing. I used automated tests to check whether the model behaves correctly when it receives different or unusual inputs.

## Dataset

| Item | Value |
|---|---:|
| Original records | 24,767 |
| Records used after cleaning | 24,727 |
| Number of input features | 13 |
| Target | Apartment price |
| Training records | 19,781 |
| Testing records | 4,946 |

The dataset was split into 80% training data and 20% testing data.

- I removed `price_per_sqm` because it is calculated from the apartment price and could cause data leakage.
- Missing numerical values are filled with the median, and missing categorical values with the most frequent value.
- Categorical features are converted using OneHotEncoder.

## Model Results

After training, the model was evaluated on the test dataset.

| Metric | Result |
|---|---:|
| MAE | 2,676,163.50 TL |
| RMSE | 6,364,949.58 TL |
| R² | 0.7679 |

MAE is the average absolute prediction error. RMSE gives more weight to larger errors. The R² score shows how well the model explains the differences in apartment prices.

## Testing

The project has 28 automated tests written with pytest. They check the model and the input validation functions.

Some things tested are:

- The model gives valid predictions.
- Repeating the same prediction gives the same result.
- Changing the order of rows does not affect the predictions.
- Batch predictions match individual predictions.
- The model can handle missing values and unseen districts.
- Small changes in apartment size do not cause very large price changes.
- Invalid property information is rejected.

The tests use two levels:

1. **Unit tests:** testing the input validation functions directly.
2. **Model and integration tests:** testing the prediction process and how validation works together with the model.

### Testing Techniques

I used two test design techniques:

- **Boundary Value Analysis:** testing apartment areas at and around the minimum and maximum allowed limits.
- **Equivalence Partitioning:** dividing inputs into valid and invalid groups and checking how each group is handled.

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

- All 28 automated tests pass.
- The `src` package has 100% code coverage.
- The tests are divided between `test_model.py` and `test_validation.py`.

## Limitations

The model is trained on a single apartment dataset, so its predictions may not represent every property in Istanbul accurately. Property prices can also change over time depending on the market and location.

The robustness tests check selected input conditions, but they cannot guarantee that every possible input will produce an accurate prediction.

## Project Structure

```text
house_price_github/
├── data/
│   └── istanbul_apartment_prices_2026.csv
├── notebooks/
│   └── exploration.ipynb
├── results/                  # created when training
│   └── house_price_model.pkl
├── src/
│   ├── __init__.py
│   ├── predict.py
│   └── validation.py
├── tests/
│   ├── test_model.py
│   └── test_validation.py
├── requirements.txt
└── train.py
```
