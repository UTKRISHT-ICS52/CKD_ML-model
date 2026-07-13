"""
=============================================================
Save Model Module
Project : Chronic Kidney Disease Prediction
Author  : Utkrisht Patel
=============================================================
"""

import os
import joblib


def save_best_model(model, model_folder, model_name):
    """
    Save the best trained machine learning model.
    """

    # Create models directory if it doesn't exist
    os.makedirs(model_folder, exist_ok=True)

    # Replace spaces with underscores for filename
    filename = model_name.replace(" ", "_") + ".pkl"

    model_path = os.path.join(model_folder, filename)

    # Save model
    joblib.dump(model, model_path)

    print("\n===================================")
    print(" Best Model Saved Successfully")
    print(f" Model Name : {model_name}")
    print(f" Saved At   : {model_path}")
    print("===================================\n")