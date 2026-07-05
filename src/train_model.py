import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import mean_absolute_error
train_df = pd.read_csv("data/raw/train.csv")
train_df.drop("Id", axis=1, inplace=True)
X = train_df.drop("SalePrice", axis=1)

y = train_df["SalePrice"]
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns
numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)
categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)
linear_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)
print("Training Linear Regression...")

linear_pipeline.fit(X_train, y_train)
linear_predictions = linear_pipeline.predict(X_valid)
linear_mae = mean_absolute_error(
    y_valid,
    linear_predictions
)

linear_r2 = r2_score(
    y_valid,
    linear_predictions
)

print("Linear Regression Results")
print("MAE :", linear_mae)
print("R2  :", linear_r2)
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        )
    ]
)
print("\nTraining Random Forest...")

rf_pipeline.fit(X_train, y_train)
rf_predictions = rf_pipeline.predict(X_valid)
rf_mae = mean_absolute_error(
    y_valid,
    rf_predictions
)

rf_r2 = r2_score(
    y_valid,
    rf_predictions
)

print("Random Forest Results")
print("MAE :", rf_mae)
print("R2  :", rf_r2)
gb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            GradientBoostingRegressor(
                random_state=42
            )
        )
    ]
)

print("\nTraining Gradient Boosting...")

gb_pipeline.fit(X_train, y_train)
gb_predictions = gb_pipeline.predict(X_valid)
gb_mae = mean_absolute_error(
    y_valid,
    gb_predictions
)

gb_r2 = r2_score(
    y_valid,
    gb_predictions
)

print("Gradient Boosting Results")
print("MAE :", gb_mae)
print("R2  :", gb_r2)
results = {
    "Linear Regression": (linear_pipeline, linear_mae),
    "Random Forest": (rf_pipeline, rf_mae),
    "Gradient Boosting": (gb_pipeline, gb_mae)
}

best_model_name = min(results, key=lambda x: results[x][1])

best_model = results[best_model_name][0]

print("\nBest Model:", best_model_name)
joblib.dump(
    best_model,
    "models/house_price_model.pkl"
)

print("Best model saved successfully!")
