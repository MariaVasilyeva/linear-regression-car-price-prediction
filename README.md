# Car Price Prediction with Linear Regression

This project focuses on predicting used car prices based on vehicle characteristics.
The main goal was to build an interpretable regression model, compare several linear modeling approaches, and deploy the final model as a Streamlit application.

The project includes:

* exploratory data analysis;
* feature preprocessing and feature engineering;
* comparison of linear regression models with regularization;
* custom business-oriented model evaluation;
* model serialization with `pickle`;
* an interactive Streamlit app for price prediction and model interpretation.

## Project Structure

```text
linear_regression/
├── app.py
├── car_price_prediction.ipynb
├── conclusions.md
├── df_train.csv
├── df_test.csv
├── model_artifact.pkl
├── preprocessing.py
├── requirements.txt
└── streamlit_car_price_prediction.mov
```

## Dataset

The project uses a used car dataset where the target variable is:

```text
selling_price
```

The dataset contains numerical, categorical, and text-based features, including:

* `name`
* `year`
* `km_driven`
* `fuel`
* `seller_type`
* `transmission`
* `owner`
* `mileage`
* `engine`
* `max_power`
* `torque`
* `seats`

## Exploratory Data Analysis

During EDA, I analyzed missing values, duplicates, feature distributions, target distribution, and correlations between variables.

Key findings:

* The target variable `selling_price` is strongly right-skewed: most cars are relatively inexpensive, while expensive cars form a long tail.
* Newer cars tend to have higher prices.
* Cars with higher mileage usually have lower prices.
* `max_power`, `engine`, and `torque` are positively related to price and may reflect a common underlying vehicle performance factor.
* Several engine-related features show signs of multicollinearity.
* The original `name` column has high cardinality but contains important information about car brand and model.

## Feature Engineering

A major part of the project was focused on extracting useful information from the `name` column.

Instead of using the full car name directly, I created a structured `brand_model` feature.
This feature combines the car brand and extracted model name, reducing noise while preserving important information about the vehicle.

Example:

```text
"Maruti Swift Dzire VDI" → "maruti swift dzire"
```

Additional preprocessing steps included:

* converting text-based numerical features into numeric format;
* handling missing values;
* scaling numerical features;
* one-hot encoding categorical variables;
* comparing different feature sets;
* grouping rare models into an `other` category in one of the experiments.

## Models Tested

I compared several linear regression approaches.

Models trained only on numerical features:

* Linear Regression;
* Linear Regression with standardized features;
* Lasso Regression;
* ElasticNet.

Models with categorical and engineered features:

* Ridge Regression;
* Linear Regression with the engineered `brand_model` feature.

Hyperparameter tuning was performed using `GridSearchCV` with cross-validation.

## Model Performance

The baseline numerical-only Linear Regression model achieved:

```text
R² ≈ 0.625
```

After adding categorical features and using Ridge Regression, model quality improved:

```text
R² ≈ 0.763
```

The strongest improvement came from feature engineering of the `brand_model` variable.

The final Streamlit model uses:

* numerical features:

  * `year`
  * `km_driven`
  * `mileage`
  * `engine`
  * `max_power`

* categorical features:

  * `brand_model`
  * `fuel`
  * `seller_type`
  * `owner`

Final model performance:

```text
R² ≈ 0.844
```

This result suggests that structured brand-model information is highly informative for used car price prediction.

## Business Metric

In addition to standard regression metrics, I implemented a custom business-oriented metric.

The metric estimates the share of predictions where the predicted price differs from the actual price by no more than 10%.

I also tested an asymmetric penalty function, where underestimating the car price is penalized more heavily than overestimating it. This reflects a realistic business scenario where undervaluing a car may be more costly than overvaluing it.

## Streamlit Application

The final model was saved as a complete pipeline artifact using `pickle`.

The Streamlit app allows users to:

* view key EDA visualizations;
* upload a CSV file with car features;
* generate predicted car prices;
* download prediction results;
* inspect model coefficients.

The app uses the saved model artifact:

```text
model_artifact.pkl
```

A short demo video is included in the repository:

```text
streamlit_car_price_prediction.mov
```

## How to Run the App Locally

Clone the repository:

```bash
git clone https://github.com/MariaVasilyeva/linear-regression-car-price-prediction.git
cd linear-regression-car-price-prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

The app will be available at:

```text
http://localhost:8501
```

## Technologies Used

* Python
* pandas
* NumPy
* scikit-learn
* matplotlib
* seaborn
* Streamlit
* pickle

## Key Takeaways

The main improvement in model quality came not from changing the regularization method, but from feature engineering.

The `brand_model` feature extracted from the original car name provided strong predictive value and significantly improved model performance.

The project demonstrates a full workflow:

```text
EDA → preprocessing → feature engineering → model comparison → business evaluation → deployment
```
