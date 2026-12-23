
from fastapi.testclient import TestClient

from api import app


# Create a test client for the FastAPI application
client = TestClient(app)


# Sample customer record for testing
sample_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 1020.0
}


# Test 1: Check whether the API root endpoint works
def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Customer Churn Prediction API is running"
    }


# Test 2: Check whether valid customer data produces a prediction
def test_predict_endpoint():

    response = client.post(
        "/predict",
        json=sample_customer
    )

    assert response.status_code == 200

    result = response.json()

    assert "churn_probability" in result
    assert "classification_threshold" in result
    assert "prediction" in result
    assert "prediction_label" in result


# Test 3: Check whether the prediction probability is valid
def test_prediction_probability():

    response = client.post(
        "/predict",
        json=sample_customer
    )

    result = response.json()

    assert 0 <= result["churn_probability"] <= 1


# Test 4: Check whether the prediction agrees with the threshold
def test_prediction_threshold():

    response = client.post(
        "/predict",
        json=sample_customer
    )

    result = response.json()

    expected_prediction = int(
        result["churn_probability"]
        >= result["classification_threshold"]
    )

    assert result["prediction"] == expected_prediction


# Test 5: Check whether an incomplete customer record is rejected
def test_missing_customer_field():

    incomplete_customer = sample_customer.copy()

    incomplete_customer.pop("tenure")

    response = client.post(
        "/predict",
        json=incomplete_customer
    )

    assert response.status_code == 422
