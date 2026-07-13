"""
=============================================================
Evaluation Module
Project : Chronic Kidney Disease Prediction
Author  : Utkrisht Patel
=============================================================
"""

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)


def evaluate_models(trained_models, X_test, y_test):

    results = []

    best_accuracy = 0
    best_model = None
    best_model_name = None

    print("\n========== MODEL EVALUATION ==========\n")

    for name, model in trained_models.items():

        # Predictions
        y_pred = model.predict(X_test)

        # Probability (for ROC-AUC)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        if y_prob is not None:
            roc_auc = roc_auc_score(y_test, y_prob)
        else:
            roc_auc = None

        mcc = matthews_corrcoef(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "ROC AUC": round(roc_auc, 4) if roc_auc else None,
            "MCC": round(mcc, 4)
        })

        print(f"{name:<22} Accuracy : {accuracy:.4f}")

        # Best Model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    # Create DataFrame
    results_df = pd.DataFrame(results)

    # Sort by Accuracy
    results_df = results_df.sort_values(
        by="Accuracy",
        ascending=False
    ).reset_index(drop=True)

    print("\n========== TOP MODELS ==========\n")
    print(results_df)

    print(f"\nBest Model : {best_model_name}")
    print(f"Best Accuracy : {best_accuracy:.4f}")

    return results_df, best_model_name, best_model