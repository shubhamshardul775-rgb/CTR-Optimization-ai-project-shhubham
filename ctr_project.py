"""
ctr_project.py
Predictive Modeling for Click-Through Rate Optimization (ConnectSphere Digital)
Author: Generated for Shubham Ashish Shardul
Usage: Place 'Advertising.csv' in the same folder and run `python ctr_project.py`

This script:
- Loads the Advertising dataset (expects CSV with header)
- Preprocesses features
- Trains Logistic Regression and Random Forest models
- Evaluates models (accuracy, precision, recall, f1, roc_auc)
- Saves metrics and figures into the working folder
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve)
import joblib
import json

OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)

def load_data(path="Advertising.csv"):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # Basic cleaning and feature selection based on typical Advertising dataset
    df = df.copy()
    # Drop columns likely irrelevant: Ad Topic Line, City, Country (if present)
    drop_cols = [c for c in ["Ad Topic Line", "City", "Country", "Index"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True, errors='ignore')
    # Rename columns to safe names
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    # Target column variations
    target_candidates = [c for c in df.columns if c.lower().startswith("clicked")]
    if not target_candidates:
        raise ValueError("Target column 'Clicked on Ad' not found in dataset. Please provide correct CSV.")
    target = target_candidates[0]
    # Encode gender if present
    if "Male" in df.columns:
        df["Male"] = df["Male"].astype(int)
    # Select numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]
    X = df[numeric_cols].copy()
    y = df[target].astype(int).copy()
    return X, y

def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    logreg = LogisticRegression(max_iter=1000, solver='liblinear')
    logreg.fit(X_train_scaled, y_train)
    y_pred_lr = logreg.predict(X_test_scaled)
    y_proba_lr = logreg.predict_proba(X_test_scaled)[:,1]

    # Random Forest (as comparative model)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:,1]

    # Metrics
    metrics = {}
    for name, y_pred, y_proba in [("LogisticRegression", y_pred_lr, y_proba_lr), ("RandomForest", y_pred_rf, y_proba_rf)]:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred).tolist()
        metrics[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": cm
        }

    # Save models and scaler
    joblib.dump(logreg, OUTPUT_DIR / "logreg_model.joblib")
    joblib.dump(rf, OUTPUT_DIR / "rf_model.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")

    # Save metrics to JSON
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Save classification reports in text
    with open(OUTPUT_DIR / "classification_reports.txt", "w") as f:
        f.write("Logistic Regression Classification Report\n")
        f.write(classification_report(y_test, y_pred_lr))
        f.write("\n\nRandom Forest Classification Report\n")
        f.write(classification_report(y_test, y_pred_rf))

    # Plot confusion matrix for logistic regression
    plt.figure(figsize=(6,5))
    sns.heatmap(confusion_matrix(y_test, y_pred_lr), annot=True, fmt='d', cmap='Blues')
    plt.title("Logistic Regression - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(OUTPUT_DIR / "confusion_matrix_logreg.png", bbox_inches='tight')
    plt.close()

    # ROC Curves
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
    plt.figure(figsize=(7,6))
    plt.plot(fpr_lr, tpr_lr, label=f"LogReg AUC={metrics['LogisticRegression']['roc_auc']:.3f}")
    plt.plot(fpr_rf, tpr_rf, label=f"RandomForest AUC={metrics['RandomForest']['roc_auc']:.3f}")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", bbox_inches='tight')
    plt.close()

    # Feature importance (from Random Forest)
    if hasattr(rf, "feature_importances_"):
        fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
        plt.figure(figsize=(8,6))
        sns.barplot(x=fi.values, y=fi.index)
        plt.title("Random Forest - Feature Importances")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "feature_importance.png", bbox_inches='tight')
        plt.close()

    return metrics

def main():
    import sys
    data_path = "Advertising.csv"
    try:
        df = load_data(data_path)
    except FileNotFoundError:
        print(f"Dataset '{data_path}' not found. Please place the CSV in the script folder. Exiting.")
        sys.exit(1)
    X, y = preprocess(df)
    metrics = train_and_evaluate(X, y)
    print("Metrics saved to ./output/metrics.json and figures saved to ./output/")
    print(metrics)

if __name__ == "__main__":
    main()