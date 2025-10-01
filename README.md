
```markdown path=/home/sankhya/Coding/Practice1/bin/ML3/README.md
# Housing Price Prediction Models

This project implements and compares two regression models, K-Nearest Neighbors (KNN) Regressor and Linear Regression, to predict median housing values using the California Housing dataset.

## Description

The script performs the following steps:
1.  Loads the housing dataset from a remote URL using `pandas`.
2.  Performs data cleaning and feature engineering. This includes:
    - Filling missing values for `total_bedrooms`.
    - Creating new features like `rooms_per_household`, `bedrooms_per_room`, and `population_per_household`.
3.  Scales the features using `sklearn.preprocessing.StandardScaler`.
4.  Splits the data into training and testing sets.
5.  Trains a `KNeighborsRegressor` model, finding the optimal `k` value (from 1 to 100) based on the R² score.
6.  Trains a `LinearRegression` model as a baseline.
7.  Evaluates both models by printing their R² scores on the test data.
8.  Generates and saves scatter plots comparing the actual vs. predicted house values for each model.

## Requirements

To run this script, you need Python 3 and the following libraries:
- pandas
- matplotlib
- scikit-learn

You can install them using pip:
```bash
pip install pandas matplotlib scikit-learn
```

## How to Run

1.  Clone or download the `main.py` script.
2.  Install the required dependencies as mentioned above.
3.  Execute the script from your terminal:
    ```bash
    python main.py
    ```

## Output

The script will produce the following:

1.  **Console Output:**
    - The best `k` value found for the KNeighborsRegressor.
    - The R² score for the KNeighborsRegressor.
    - The R² score for the LinearRegression model.

2.  **Image Files:**
    - `KRegressor.png`: A scatter plot showing the performance of the KNeighborsRegressor.
    - `LRegressor.png`: A scatter plot showing the performance of the LinearRegression model.

