
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(DATA_PATH)

# Reproduce original target and feature preparation
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype("string").str.strip(),
    errors="coerce"
)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Reproduce original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save test features and actual labels together
test_df = X_test.copy()
test_df["Churn"] = y_test

output_path = OUTPUT_DIR / "test.csv"
test_df.to_csv(output_path, index=False)

print("Test dataset saved:", output_path)
print("Test records:", len(test_df))
print("Test dataset shape:", test_df.shape)
