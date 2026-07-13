"""
=============================================================
Project : Chronic Kidney Disease Prediction using Machine Learning
Author  : Utkrisht Patel
"""
import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd

# -----------------------------
# Import Custom Modules
# -----------------------------
from preprocessing import preprocess_data
from train_models import train_all_models
from evaluation import evaluate_models
from visualization import generate_visualizations
from save_model import save_best_model

# ============================================================
# Configuration
# ============================================================

DATASET_PATH = "Chronic_Kidney_Disease_200K_40Columns.csv"

TARGET_COLUMN = "class"          # <-- Change after checking dataset

RESULT_FOLDER = "Results"

MODEL_FOLDER = "models"

# ============================================================
# Create folders
# ============================================================

os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# ============================================================
# Main Function
# ============================================================

def main():

    print("="*60)
    print(" Chronic Kidney Disease Prediction Project ")
    print("="*60)

    # ------------------------------------
    # Load Dataset
    # ------------------------------------
    print("\nLoading Dataset...")

    df = pd.read_csv(DATASET_PATH)

    print("Dataset Loaded Successfully")

    print("Dataset Shape :", df.shape)

    # ------------------------------------
    # Preprocessing
    # ------------------------------------

    print("\nPreprocessing Dataset...")

    X_train, X_test, y_train, y_test = preprocess_data(
        df,
        TARGET_COLUMN
    )
    print("Preprocessing Completed.")

    # ------------------------------------
    # Train Models
    # ------------------------------------

    print("\nTraining Machine Learning Models...")

    trained_models = train_all_models(
        X_train,
        y_train
    )
    print("Training Completed.")

    # ------------------------------------
    # Evaluate
    # ------------------------------------

    print("\nEvaluating Models...")

    results, best_model_name, best_model = evaluate_models(
        trained_models,
        X_test,
        y_test
    )

    print(results)

    # ------------------------------------
    # Save CSV
    # ------------------------------------

    results.to_csv(
        os.path.join(
            RESULT_FOLDER,
            "Model_Comparison.csv"
        ),
        index=False
    )

    # ------------------------------------
    # Save Best Model
    # ------------------------------------

    save_best_model(
        best_model,
        MODEL_FOLDER,
        best_model_name
    )

    # ------------------------------------
    # Visualization
    # ------------------------------------

    generate_visualizations(
        best_model,
        X_test,
        y_test,
        RESULT_FOLDER
    )

    print("\nBest Model :", best_model_name)

    print("\nAll Results Saved Successfully.")

    print("\nProject Completed Successfully.")

# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    main()