import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
train_df = pd.read_csv("data/raw/train.csv")
test_df = pd.read_csv("data/raw/test.csv")
print("Training Dataset Shape:")
print(train_df.shape)

print("\nTesting Dataset Shape:")
print(test_df.shape)
# Remove Id column
train_df.drop("Id", axis=1, inplace=True)

# Save test Ids
test_ids = test_df["Id"]

# Remove Id column from test data
test_df.drop("Id", axis=1, inplace=True)
# Separate input features and target
X = train_df.drop("SalePrice", axis=1)

y = train_df["SalePrice"]
print(X.head())
print(y.head())
# Find numeric columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns

# Find categorical columns
categorical_cols = X.select_dtypes(include=["object"]).columns
print("Numeric Columns:", len(numeric_cols))
print("Categorical Columns:", len(categorical_cols))
# Create numeric imputer
num_imputer = SimpleImputer(strategy="median")

# Fill missing values in training data
X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])

# Fill missing values in test data
test_df[numeric_cols] = num_imputer.transform(test_df[numeric_cols])
# Create categorical imputer
cat_imputer = SimpleImputer(strategy="most_frequent")

# Fill missing values in training data
X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# Fill missing values in test data
test_df[categorical_cols] = cat_imputer.transform(test_df[categorical_cols])
print("Missing values in categorical columns:")
print(X[categorical_cols].isnull().sum().sum())
print(X[numeric_cols].isnull().sum().sum())
# Dictionary to store encoders
label_encoders = {}

# Convert text columns into numbers
for col in categorical_cols:
    encoder = LabelEncoder()

    X[col] = encoder.fit_transform(X[col])

    test_df[col] = encoder.transform(test_df[col])

    label_encoders[col] = encoder
    print(X.head())
print("Training Missing Values:")
print(X.isnull().sum().sum())

print("Testing Missing Values:")
print(test_df.isnull().sum().sum())
processed_train = X.copy()

processed_train["SalePrice"] = y
processed_train.to_csv(
    "data/processed/train_processed.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_processed.csv",
    index=False
)

print("Processed files saved successfully!")