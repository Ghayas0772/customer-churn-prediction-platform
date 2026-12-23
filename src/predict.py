
from pathlib import Path
import joblib
import json


# Find project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load model artifacts
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_churn.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r") as file:
    model_config = json.load(file)


def predict_customer_churn(customer_data):

    probability = model.predict_proba(customer_data)[0, 1]

    threshold = model_config["classification_threshold"]

    prediction = int(probability >= threshold)

    return {
        "churn_probability": round(float(probability), 4),
        "classification_threshold": threshold,
        "prediction": prediction,
        "prediction_label": "Churn" if prediction == 1 else "No Churn"
    }
