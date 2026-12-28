import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "ev_charging_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "charger_failure_model.json"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

print("Loading EV charging dataset...")

df = pd.read_csv(DATA_PATH)

target = "failure_next_7_days"

X = df.drop(columns=["session_id", "start_time", target])
y = df[target]

categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
X = pd.get_dummies(X, columns=categorical_columns, dtype=int)

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

print("Dataset shape:", df.shape)
print("Features:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    scale_pos_weight=negative_count / max(positive_count, 1),
    eval_metric="logloss",
    random_state=42,
    n_jobs=2
)

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(y_test, predictions, zero_division=0)),
    "recall": float(recall_score(y_test, predictions, zero_division=0)),
    "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    "dataset_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "features": X.columns.tolist()
}

model.save_model(str(MODEL_PATH))

with open(METRICS_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nMODEL EVALUATION")
print(classification_report(y_test, predictions, zero_division=0))

print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
print("Precision:", round(metrics["precision"] * 100, 2), "%")
print("Recall:", round(metrics["recall"] * 100, 2), "%")
print("F1 Score:", round(metrics["f1_score"] * 100, 2), "%")
print("ROC-AUC:", round(metrics["roc_auc"], 4))

print("\nModel saved:", MODEL_PATH)
print("Metrics saved:", METRICS_PATH)
print("\nTraining completed successfully!")
