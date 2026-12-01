"""Train and evaluate attrition models; save the best model pipeline."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "employee_attrition.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TARGET = "Attrition"

def load_data(path):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")
    df = df.dropna(subset=[TARGET]).copy()
    y = df[TARGET].astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    )
    if y.isna().any():
        raise ValueError("Attrition target must contain Yes/No or 1/0 values.")
    X = df.drop(columns=[TARGET])
    # Remove common identifier columns if present.
    X = X.drop(columns=[c for c in X.columns if c.lower() in {"employeenumber", "employeeid", "id"}],
               errors="ignore")
    return X, y.astype(int)

def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")
    X, y = load_data(DATA_PATH)
    if y.nunique() < 2:
        raise ValueError("Training requires both attrition classes (Yes and No).")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }
    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator)
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities))
        }
        results[name] = metrics
        fitted[name] = pipeline
        print(f"\n{name}: {metrics}")
        print(classification_report(y_test, predictions, target_names=["Stay", "Leave"], zero_division=0))

    # Select by ROC-AUC, a ranking metric; inspect recall/precision as well.
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted[best_name]
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "attrition_model.joblib")
    metadata = {
        "model_name": best_name,
        "feature_columns": X.columns.tolist(),
        "metrics": results,
        "risk_thresholds": {"low_max": 30, "medium_max": 60}
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    probs = best_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], ["Stay", "Leave"])
    ax.set_yticks([0, 1], ["Stay", "Leave"])
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    RocCurveDisplay.from_predictions(y_test, probs)
    plt.title(f"ROC Curve — {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=160)
    plt.close()
    print(f"\nBest model: {best_name}. Saved to models/attrition_model.joblib")
    print(f"Metrics saved to models/model_metadata.json")

if __name__ == "__main__":
    main()
