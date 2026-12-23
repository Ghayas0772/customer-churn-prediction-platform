
from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_customer_churn


# Initialize FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn using Machine Learning",
    version="1.0.0"
)


# Define incoming customer data structure
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerData):

    customer_dict = customer.model_dump()

    import pandas as pd

    customer_df = pd.DataFrame([customer_dict])

    result = predict_customer_churn(customer_df)

    return result
