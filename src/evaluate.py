import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
train_df = pd.read_csv("data/raw/train.csv")
train_df.drop("Id", axis=1, inplace=True)
X = train_df.drop("SalePrice", axis=1)

y = train_df["SalePrice"]
X = train_df.drop("SalePrice", axis=1)

y = train_df["SalePrice"]
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = joblib.load("models/house_price_model.pkl")
predictions = model.predict(X_valid)
mae = mean_absolute_error(y_valid, predictions)

mse = mean_squared_error(y_valid, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_valid, predictions)
print("Model Evaluation")

print("----------------")

print("MAE :", mae)

print("MSE :", mse)

print("RMSE:", rmse)

print("R2 :", r2)
with open("outputs/evaluation.txt", "w") as file:

    file.write("House Price Prediction Evaluation\n\n")

    file.write(f"MAE : {mae}\n")

    file.write(f"MSE : {mse}\n")

    file.write(f"RMSE : {rmse}\n")

    file.write(f"R2 Score : {r2}\n")

print("Evaluation saved.")
plt.figure(figsize=(8,6))

plt.scatter(y_valid, predictions)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted House Prices")

plt.savefig("outputs/actual_vs_predicted.png")

plt.show()
residuals = y_valid - predictions

plt.figure(figsize=(8,6))

plt.scatter(predictions, residuals)

plt.axhline(y=0)

plt.xlabel("Predicted Price")

plt.ylabel("Residual")

plt.title("Residual Plot")

plt.savefig("outputs/residual_plot.png")

plt.show()