import os
import json
import joblib
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

DATA_PATH = "data/heart.csv"
MODEL_DIR = "models"


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if os.path.getsize(DATA_PATH) == 0:
        raise ValueError(f"Dataset file is empty: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Dataset loaded but contains no rows.")

    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    print("\nTarget value counts before split:")
    print(df["target"].value_counts())

    if df["target"].nunique() < 2:
        raise ValueError(
            "The target column contains only one class. "
            "Please use a dataset with both 0 and 1 values."
        )

    X = df.drop(columns=["target"])
    y = df["target"]

    return X, y


def train_model(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "bootstrap": [True]
    }

    rf = RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )

    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring="recall",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    if len(model.classes_) < 2:
        raise ValueError(
            f"Model was trained on only one class: {model.classes_}. "
            "Please check your dataset target values."
        )

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }

    return metrics


def save_files(model, X_train, feature_names, metrics):
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    feature_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    background_path = os.path.join(MODEL_DIR, "X_train_background.pkl")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")

    joblib.dump(model, model_path)
    joblib.dump(list(feature_names), feature_path)

    background = X_train.sample(min(100, len(X_train)), random_state=42)
    joblib.dump(background, background_path)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved: {model_path}")
    print(f"Saved: {feature_path}")
    print(f"Saved: {background_path}")
    print(f"Saved: {metrics_path}")


def main():
    print("Loading dataset...")
    X, y = load_data()

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print("\nTraining target counts:")
    print(y_train.value_counts())

    print("\nTesting target counts:")
    print(y_test.value_counts())

    print("Training Random Forest model...")
    model, best_params = train_model(X_train, y_train)

    print("Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)
    metrics["best_params"] = best_params

    print("Saving model files...")
    save_files(model, X_train, X.columns, metrics)

    print("\nTraining complete.")
    print("Best Parameters:", best_params)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()