
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_churn.joblib"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

# --------------------------------------------------
# 2. Load the saved model and labeled test dataset
# --------------------------------------------------

model = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_DATA_PATH)

# Separate features and actual target labels
y_test = test_df.pop("Churn").astype(int)
X_test = test_df

# --------------------------------------------------
# 3. Generate predictions and probabilities
# --------------------------------------------------

y_prob = model.predict_proba(X_test)[:, 1]

threshold = 0.30
y_pred = (y_prob >= threshold).astype(int)

# --------------------------------------------------
# 4. Calculate evaluation metrics
# --------------------------------------------------

print("\nMODEL EVALUATION RESULTS")
print("=" * 45)

print("Model:", type(model).__name__)
print("Test records:", len(X_test))
print("Features:", X_test.shape[1])
print("Threshold:", threshold)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1-score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
print("Average Precision:", round(average_precision_score(y_test, y_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"]
))
