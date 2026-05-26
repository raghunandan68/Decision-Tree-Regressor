import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

st.set_page_config(page_title="Decision Tree Regressor", layout="wide")

st.title("Decision Tree Regression")

st.header("1. Data Ingestion")

st.success("✅ California Housing Dataset Loaded Successfully")

@st.cache_data
def load_data():

    data = fetch_california_housing(as_frame=True)

    df = data.frame

    raw_path = os.path.join(RAW_DIR, "housing.csv")

    df.to_csv(raw_path, index=False)

    np.random.seed(42)

    for col in df.columns[:-1]:
        df.loc[df.sample(frac=0.1).index, col] = np.nan

    return df

df = load_data()

st.dataframe(df, use_container_width=True)

st.header("2. Data Cleaning")

strategy = st.selectbox(
    "Missing Value Strategy",
    ["Mean", "Median", "Most Frequent", "Drop Rows"]
)

df_clean = df.copy()

if strategy == "Drop Rows":
    df_clean = df_clean.dropna()

else:
    fill_map = {
        "Mean": "mean",
        "Median": "median",
        "Most Frequent": "most_frequent"
    }

    imputer = SimpleImputer(strategy=fill_map[strategy])

    cols = df_clean.select_dtypes(include=np.number).columns

    df_clean[cols] = imputer.fit_transform(df_clean[cols])

st.dataframe(df_clean, use_container_width=True)

if st.button("Save Cleaned Dataset"):

    path = os.path.join(CLEAN_DIR, "cleaned_housing.csv")

    df_clean.to_csv(path, index=False)

    st.success("✅ Dataset Saved Successfully")

st.header("3. Load Cleaned Dataset")

files = [f for f in os.listdir(CLEAN_DIR) if "housing" in f]

if not files:
    st.warning("No cleaned dataset found")
    st.stop()

file = st.selectbox("Select Dataset", files)

data = pd.read_csv(os.path.join(CLEAN_DIR, file))

st.dataframe(data, use_container_width=True)

st.header("4. Model Training")

X = data.drop(columns=["MedHouseVal"])
y = data["MedHouseVal"]

scaler = StandardScaler()

X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

param_grid = {
    "criterion": ["squared_error", "friedman_mse"],
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10]
}

grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)

mse = mean_squared_error(y_test, pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, pred)

st.success(f"R² Score: {r2:.2f}")

st.write("Best Parameters:", grid.best_params_)

st.write("Best CV Score:", grid.best_score_)

st.write("Mean Absolute Error:", round(mae, 2))

st.write("Mean Squared Error:", round(mse, 2))

st.write("Root Mean Squared Error:", round(rmse, 2))

st.header("5. Actual vs Predicted Values")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": pred
})

st.dataframe(results.head(20), use_container_width=True)

st.header("6. Visualization")

fig, ax = plt.subplots(figsize=(8, 6))

sns.scatterplot(
    x=y_test,
    y=pred,
    color="green",
    ax=ax
)

ax.set_xlabel("Actual Values")

ax.set_ylabel("Predicted Values")

ax.set_title("Actual vs Predicted")

st.pyplot(fig)

st.header("7. Residual Plot")

residuals = y_test - pred

fig2, ax2 = plt.subplots(figsize=(8, 6))

sns.histplot(
    residuals,
    kde=True,
    color="orange",
    ax=ax2
)

ax2.set_title("Residual Distribution")

st.pyplot(fig2)

st.header("8. Save Model")

model_path = os.path.join(
    MODEL_DIR,
    "decision_tree_regressor.pkl"
)

with open(model_path, "wb") as f:
    pickle.dump(model, f)

st.success(f"✅ Model Saved At: {model_path}")

st.header("9. Sample Predictions")

sample = pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": pred[:10]
})

st.dataframe(sample, use_container_width=True)