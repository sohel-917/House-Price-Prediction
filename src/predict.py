import pandas as pd
import joblib
model = joblib.load("models/house_price_model.pkl")
test_df = pd.read_csv("data/raw/test.csv")
test_ids = test_df["Id"]
test_df = test_df.drop("Id", axis=1)
predictions = model.predict(test_df)
submission = pd.DataFrame({
    "Id": test_ids,
    "SalePrice": predictions
})
submission.to_csv(
    "outputs/predictions.csv",
    index=False
)

print("Predictions saved successfully!")