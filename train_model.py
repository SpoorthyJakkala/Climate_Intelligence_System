
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/historical_weather.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["city", "date"]
).reset_index(drop=True)

print("Dataset loaded:", len(df), "records")


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

for column in ["temperature_mean", "rainfall"]:

    for lag in [1, 2, 3, 7]:

        df[f"{column}_lag_{lag}"] = (
            df.groupby("city")[column].shift(lag)
        )

df["temperature_rolling_7"] = (
    df.groupby("city")["temperature_mean"]
    .transform(lambda x: x.rolling(7).mean())
)

df["rainfall_rolling_7"] = (
    df.groupby("city")["rainfall"]
    .transform(lambda x: x.rolling(7).mean())
)

# Seasonal features
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.day_of_year

# Cyclical representation of annual seasonality
df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365.25
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365.25
)

# Predict the next day's weather
df["target_temperature"] = (
    df.groupby("city")["temperature_mean"].shift(-1)
)

df["target_rainfall"] = (
    df.groupby("city")["rainfall"].shift(-1)
)

df = df.dropna().copy()


# ==========================================
# 3. SELECT FEATURES
# ==========================================

features = [
    "city",
    "month",
    "day_of_year",
    "day_sin",
    "day_cos",
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "rainfall",
    "humidity",
    "wind_speed",
    "temperature_mean_lag_1",
    "temperature_mean_lag_2",
    "temperature_mean_lag_3",
    "temperature_mean_lag_7",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_7",
    "temperature_rolling_7",
    "rainfall_rolling_7"
]

X = df[features]

targets = {
    "Temperature": df["target_temperature"],
    "Rainfall": df["target_rainfall"]
}


# ==========================================
# 4. TIME-BASED TRAIN TEST SPLIT
# ==========================================

train_mask = df["date"] < "2025-01-01"
test_mask = df["date"] >= "2025-01-01"

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. DEFINE FIVE MODELS
# ==========================================

def get_models():

    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }


# ==========================================
# 6. PREPROCESSING
# ==========================================

def create_pipeline(regressor):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "city_encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                ["city"]
            )
        ],
        remainder="passthrough"
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])


# ==========================================
# 7. TRAIN AND COMPARE MODELS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("data/analysis", exist_ok=True)

all_results = []
best_models = {}

for target_name, y in targets.items():

    print("\n====================================")
    print("PREDICTING:", target_name.upper())
    print("====================================")

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    results = []

    best_mae = float("inf")
    best_model = None
    best_model_name = None

    for model_name, regressor in get_models().items():

        print(f"\nTraining {model_name}...")

        model = create_pipeline(regressor)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        print(f"MAE: {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        print(f"R2: {r2:.3f}")

        results.append({
            "Target": target_name,
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        # Lower MAE is our primary selection criterion
        if mae < best_mae:

            best_mae = mae
            best_model = model
            best_model_name = model_name

    # Store best model for this target
    best_models[target_name] = best_model_name

    joblib.dump(
        best_model,
        f"models/best_{target_name.lower()}_model.pkl"
    )

    print("\nBEST MODEL FOR", target_name)
    print(best_model_name)
    print("Best MAE:", round(best_mae, 3))

    all_results.extend(results)


# ==========================================
# 8. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    ["Target", "MAE"]
)

results_df.to_csv(
    "data/analysis/model_comparison.csv",
    index=False
)

print("\n====================================")
print("FINAL MODEL COMPARISON")
print("====================================")

print(results_df.to_string(index=False))

print("\n====================================")
print("SELECTED MODELS")
print("====================================")

print("Temperature:", best_models["Temperature"])
print("Rainfall:", best_models["Rainfall"])

print("\nBest models saved in models folder!")

print("Comparison saved in data/analysis/model_comparison.csv")
