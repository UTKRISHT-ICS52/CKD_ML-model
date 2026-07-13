"""
=============================================================
Visualization Module
Project : Chronic Kidney Disease Prediction
Author  : Utkrisht Patel
=============================================================
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


def generate_visualizations(model, X_test, y_test, result_folder):

    print("\nGenerating Visualizations...\n")

    os.makedirs(result_folder, exist_ok=True)

    # ======================================================
    # Confusion Matrix
    # ======================================================

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        os.path.join(result_folder, "Confusion_Matrix.png"),
        dpi=300
    )

    plt.close()

    # ======================================================
    # ROC Curve
    # ======================================================

    if hasattr(model, "predict_proba"):

        RocCurveDisplay.from_estimator(
            model,
            X_test,
            y_test
        )

        plt.title("ROC Curve")

        plt.tight_layout()

        plt.savefig(
            os.path.join(result_folder, "ROC_Curve.png"),
            dpi=300
        )

        plt.close()

    # ======================================================
    # Feature Importance
    # ======================================================

    if hasattr(model, "feature_importances_"):

        importance = model.feature_importances_

        features = X_test.columns

        sorted_idx = importance.argsort()[::-1]

        plt.figure(figsize=(10,6))

        plt.bar(
            range(len(features)),
            importance[sorted_idx]
        )

        plt.xticks(
            range(len(features)),
            features[sorted_idx],
            rotation=90
        )

        plt.title("Feature Importance")

        plt.tight_layout()

        plt.savefig(
            os.path.join(result_folder, "Feature_Importance.png"),
            dpi=300
        )

        plt.close()

    print("Visualizations Saved Successfully!")