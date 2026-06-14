import re
import pickle

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin


# ---------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)


# ---------------------------------------------------------------------
# Custom feature engineering transformer
# ---------------------------------------------------------------------
# This class must be defined before loading the pickle file,
# because the saved pipeline uses this custom transformer.

class BrandModelExtractor(BaseEstimator, TransformerMixin):
    """
    Custom transformer for extracting brand and brand-model features
    from the original car name column.
    """

    def __init__(self, brand_models):
        self.brand_models = brand_models

    def fit(self, X, y=None):
        return self

    def extract_full_model(self, row):
        brand = row["brand"]
        name = row["name"]

        if brand not in self.brand_models:
            return f"{brand} unknown"

        # Longer model names are checked first to avoid partial matches.
        models = sorted(self.brand_models[brand], key=len, reverse=True)

        for model in models:
            if re.search(rf"\b{re.escape(model)}\b", name):
                return f"{brand} {model}"

        return f"{brand} unknown"

    def transform(self, X):
        X = X.copy()

        # Normalize car names before extracting brand and model.
        X["name"] = X["name"].str.lower()

        # Extract the brand as the first word in the car name.
        # This matches the logic used during model training.
        X.insert(1, "brand", X["name"].str.split().str[0])

        # Extract the structured brand-model feature.
        X["brand_model"] = X.apply(self.extract_full_model, axis=1)

        return X


# ---------------------------------------------------------------------
# Cached data and model loading
# ---------------------------------------------------------------------

@st.cache_resource
def load_model_artifact():
    """
    Load the saved model artifact from disk.
    The artifact contains the trained pipeline and model coefficients.
    """
    with open("model_artifact.pkl", "rb") as f:
        artifact = pickle.load(f)
    return artifact


@st.cache_data
def load_eda_data():
    """
    Load the training dataset used for EDA visualizations.
    """
    return pd.read_csv("df_train.csv")


artifact = load_model_artifact()
model = artifact["model"]
coeff_df = artifact["coeff_df"]
required_features = artifact.get("all_features", [])


# ---------------------------------------------------------------------
# App title and project description
# ---------------------------------------------------------------------

st.title("Car Price Prediction with Linear Regression")

st.write(
    "This Streamlit app demonstrates an end-to-end car price prediction model. "
    "It includes exploratory data analysis, CSV-based price prediction, "
    "and model coefficient visualization."
)


# ---------------------------------------------------------------------
# Section 1: EDA visualizations
# ---------------------------------------------------------------------

st.header("EDA: Main Visualizations")

df_eda = load_eda_data()

st.write("Training dataset preview:")
st.dataframe(df_eda.head())


# Pairplot of selected numerical features.
# The dataset is sampled to keep the app responsive on Streamlit Cloud.

st.subheader("Pairplot of Key Numerical Features")

pairplot_cols = [
    "selling_price",
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power"
]

available_pairplot_cols = [
    col for col in pairplot_cols
    if col in df_eda.columns
]

if len(available_pairplot_cols) >= 2:
    df_pairplot = df_eda[available_pairplot_cols].dropna()

    if len(df_pairplot) > 1000:
        df_pairplot = df_pairplot.sample(n=1000, random_state=42)

    pairplot = sns.pairplot(
        df_pairplot,
        diag_kind="kde"
    )

    st.pyplot(pairplot.fig)
    plt.close(pairplot.fig)
else:
    st.warning("Not enough numerical columns available for pairplot visualization.")


# Pearson correlation heatmap for numerical features.

st.subheader("Pearson Correlation Matrix of Numerical Features")

corr_matrix = df_eda.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    annot=True,
    fmt=".2f",
    ax=ax
)

ax.set_title(
    "Pearson Correlation Matrix of Numerical Features",
    pad=20,
    fontsize=12
)

st.pyplot(fig)
plt.close(fig)


# ---------------------------------------------------------------------
# Section 2: CSV upload and model prediction
# ---------------------------------------------------------------------

st.header("Upload CSV File for Price Prediction")

st.write(
    "Upload a CSV file with car features. "
    "The file should contain the same raw columns that were used during model training, "
    "including the `name` column."
)

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(input_df.head())

    # Check whether required raw columns are present in the uploaded file.
    missing_features = [
        col for col in required_features
        if col not in input_df.columns
    ]

    if missing_features:
        st.error(
            "The uploaded file is missing the following required columns: "
            + ", ".join(missing_features)
        )
    else:
        try:
            predictions = model.predict(input_df)

            result_df = input_df.copy()
            result_df["predicted_price"] = predictions

            st.subheader("Prediction Results")

            columns_to_show = ["name", "predicted_price"]

            if "selling_price" in result_df.columns:
                columns_to_show.insert(1, "selling_price")

            available_columns_to_show = [
                col for col in columns_to_show
                if col in result_df.columns
            ]

            st.dataframe(result_df[available_columns_to_show].head(20))

            # Allow users to download the prediction results.
            csv_result = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download predictions as CSV",
                data=csv_result,
                file_name="car_price_predictions.csv",
                mime="text/csv"
            )

        except Exception as error:
            st.error("Prediction failed.")
            st.exception(error)
else:
    st.info("Upload a CSV file to generate predictions.")


# ---------------------------------------------------------------------
# Section 3: Model coefficient visualization
# ---------------------------------------------------------------------

st.header("Model Coefficients")

st.write(
    "The chart below shows the learned linear model coefficients. "
    "Positive coefficients increase the predicted price, while negative coefficients "
    "decrease it. Numerical features are highlighted in blue."
)

# Add absolute coefficient values for ranking.
coef_plot = coeff_df.copy()
coef_plot["abs_coefficient"] = coef_plot["coefficient"].abs()

# The full coefficient list can be very long after one-hot encoding.
# A slider allows the user to inspect the most influential features.

top_n = st.slider(
    "Number of coefficients to display",
    min_value=10,
    max_value=min(100, len(coef_plot)),
    value=min(30, len(coef_plot)),
    step=5
)

coef_plot = (
    coef_plot
    .sort_values("abs_coefficient", ascending=False)
    .head(top_n)
    .sort_values("coefficient", ascending=True)
)

fig_height = max(8, len(coef_plot) * 0.45)
fig, ax = plt.subplots(figsize=(12, fig_height))

colors = [
    "red" if value < 0 else "green"
    for value in coef_plot["coefficient"]
]

ax.barh(
    coef_plot["feature"],
    coef_plot["coefficient"],
    color=colors
)

ax.axvline(0, color="black", linewidth=1)
ax.set_title("Top Model Coefficients by Absolute Value")
ax.set_xlabel("Coefficient value")
ax.margins(y=0.01)

# Highlight numerical features in blue.
for label in ax.get_yticklabels():
    text = label.get_text()

    if text.startswith("numerical__"):
        label.set_color("blue")
        label.set_fontweight("bold")

st.pyplot(fig)
plt.close(fig)


# ---------------------------------------------------------------------
# Optional: show the coefficient table
# ---------------------------------------------------------------------

with st.expander("Show coefficient table"):
    st.dataframe(
        coeff_df
        .assign(abs_coefficient=coeff_df["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
    )
