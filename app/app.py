import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="🏠 House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.sidebar.title("🏠 House Price Prediction")

st.sidebar.markdown("---")

st.sidebar.write("### Project Information")

st.sidebar.info(
    """
    **Model:** Gradient Boosting

    **Dataset:** Kaggle House Prices

    **Task:** Predict House Prices
    """
)
st.title("🏠 House Price Prediction")

st.markdown("""
Predict house prices using a trained Machine Learning model.
Upload the Kaggle **test.csv** file and download the predicted prices.
""")

st.markdown("---")
model = joblib.load("models/house_price_model.pkl")

st.title("🏠 House Price Prediction System")
st.sidebar.title("Navigation")

st.sidebar.success("Upload CSV File")
st.write(
    """
    Upload a house dataset and predict the Sale Price using our trained Machine Learning model.
    """
)
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)
if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")

    st.dataframe(data.head())
    if st.button("Predict House Prices"):
                ids = data["Id"]
                data = data.drop("Id", axis=1)
                prediction = model.predict(data)
                result = pd.DataFrame({
            "Id": ids,
            "SalePrice": prediction
        })
                st.subheader("Prediction Results")

                st.dataframe(result)
                st.success("✅ Prediction completed successfully!")
                st.info(f"Total Houses Predicted: {len(result)}")

                csv = result.to_csv(index=False)

                st.download_button(
            "Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )
                st.markdown("---")

st.caption("Developed by Sohel | House Price Prediction Internship Project")


    
    