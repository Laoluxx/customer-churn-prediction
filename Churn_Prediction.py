from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)

# ==========================
# SET PROJECT PATHS
# ==========================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHARTS_DIR = BASE_DIR / "charts"
OUTPUTS_DIR = BASE_DIR / "outputs"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

print("Base directory:", BASE_DIR)
print("Charts folder:", CHARTS_DIR)
print("Outputs folder:", OUTPUTS_DIR)

# ==========================
# LOAD DATA
# ==========================
file_path = DATA_DIR / "telco_churn.csv"
df = pd.read_csv("Customer_Churn_Prediction/telco_churn.csv")

print(df.head())
print(df.info())

# ==========================
# DATA CLEANING
# ==========================
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna().copy()
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df.to_csv(OUTPUTS_DIR / "cleaned_data.csv", index=False)

# ==========================
# EDA
# ==========================
sns.set(style="whitegrid")

plt.figure(figsize=(6, 4))
sns.countplot(x="Churn", data=df)
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "churn_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn by Contract Type")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "churn_by_contract.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(x="InternetService", hue="Churn", data=df)
plt.title("Churn by Internet Service")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "churn_by_internet_service.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================
# FEATURE ENGINEERING
# ==========================
df = df.drop("customerID", axis=1)
df = pd.get_dummies(df, drop_first=True)

# ==========================
# SPLIT DATA
# ==========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# SCALE FEATURES
# ==========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================
# TRAIN MODEL
# ==========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ==========================
# PREDICTIONS
# ==========================
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# ==========================
# EVALUATION
# ==========================
accuracy = accuracy_score(y_test, predictions)
roc = roc_auc_score(y_test, probabilities)

print("Accuracy:", accuracy)
print("ROC AUC:", roc)
print("\nClassification Report\n")
print(classification_report(y_test, predictions))

with open(OUTPUTS_DIR / "model_metrics.txt", "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"ROC AUC: {roc:.4f}\n\n")
    f.write(classification_report(y_test, predictions))

# ==========================
# CONFUSION MATRIX
# ==========================
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================
# ROC CURVE
# ==========================
fpr, tpr, _ = roc_curve(y_test, probabilities)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(CHARTS_DIR / "roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================
# FEATURE IMPORTANCE
# ==========================
importance = pd.Series(model.coef_[0], index=X.columns).sort_values()

plt.figure(figsize=(10, 12))
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================
# SAVE SAMPLE PREDICTIONS
# ==========================
sample_predictions = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions,
    "Probability": probabilities
})

sample_predictions.to_csv(OUTPUTS_DIR / "predictions_sample.csv", index=False)

print("\nDone.")
print("Saved charts to:", CHARTS_DIR)
print("Saved outputs to:", OUTPUTS_DIR)