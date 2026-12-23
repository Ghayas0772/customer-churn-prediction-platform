
from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_churn.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"

REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

# Reproduce the original notebook's TotalCharges conversion
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype("string").str.strip(),
    errors="coerce"
)

# Separate features and target
X = df.drop(
    columns=["Churn", "customerID"],
    errors="ignore"
)

y = df["Churn"].map({"No": 0, "Yes": 1})

if y.isna().any():
    raise ValueError("Target contains unexpected or missing values.")

print("Dataset shape:", df.shape)
print("Feature shape:", X.shape)
print("Target distribution:")
print(y.value_counts())


# ============================================================
# 3. RECREATE ORIGINAL TRAIN/TEST SPLIT
# ============================================================

print("\nRecreating original train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ============================================================
# 4. LOAD SAVED MODEL AND CONFIGURATION
# ============================================================

print("\nLoading saved model...")

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

threshold = config["classification_threshold"]

print("Model:", config["model_name"])
print("Configured threshold:", threshold)
print("Model classes:", model.classes_)


# ============================================================
# 5. GENERATE PREDICTION PROBABILITIES
# ============================================================

print("\nGenerating predictions...")

# The saved Pipeline handles preprocessing automatically.
y_prob = model.predict_proba(X_test)[:, 1]

# Confirm probability output
print("Number of probabilities:", len(y_prob))
print("Minimum probability:", round(y_prob.min(), 4))
print("Maximum probability:", round(y_prob.max(), 4))


# ============================================================
# 6. CALCULATE THRESHOLD-INDEPENDENT METRICS
# ============================================================

roc_auc = roc_auc_score(y_test, y_prob)

average_precision = average_precision_score(
    y_test,
    y_prob
)

print("\n" + "=" * 60)
print("THRESHOLD-INDEPENDENT PERFORMANCE")
print("=" * 60)

print("ROC-AUC:", round(roc_auc, 4))
print("Average Precision:", round(average_precision, 4))


# ============================================================
# 7. EVALUATE AT TWO CLASSIFICATION THRESHOLDS
# ============================================================

for current_threshold in [0.50, threshold]:

    y_pred = (y_prob >= current_threshold).astype(int)

    print("\n" + "=" * 60)
    print(f"PERFORMANCE AT THRESHOLD {current_threshold}")
    print("=" * 60)

    print("Accuracy:",
          round(accuracy_score(y_test, y_pred), 4))

    print("Precision:",
          round(precision_score(y_test, y_pred, zero_division=0), 4))

    print("Recall:",
          round(recall_score(y_test, y_pred, zero_division=0), 4))

    print("F1-score:",
          round(f1_score(y_test, y_pred, zero_division=0), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))


# ============================================================
# 8. CONFUSION MATRIX AT CONFIGURED THRESHOLD
# ============================================================

y_pred_final = (y_prob >= threshold).astype(int)

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_final,
    display_labels=["No Churn", "Churn"],
    cmap="Blues",
    ax=ax
)

ax.set_title(f"Confusion Matrix - Threshold {threshold}")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.close(fig)


# ============================================================
# 9. ROC CURVE
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    name=f"Logistic Regression (AUC={roc_auc:.3f})",
    ax=ax
)

ax.set_title("ROC Curve - Customer Churn")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "roc_curve.png",
    dpi=150
)

plt.close(fig)


# ============================================================
# 10. PRECISION-RECALL CURVE
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_prob,
    name=f"Logistic Regression (AP={average_precision:.3f})",
    ax=ax
)

ax.set_title("Precision-Recall Curve - Customer Churn")

fig.tight_layout()

fig.savefig(
    REPORT_DIR / "precision_recall_curve.png",
    dpi=150
)

plt.close(fig)


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED")
print("=" * 60)

print("Evaluation reports saved to:")
print(REPORT_DIR)
