"""
Preprocessing Module
Project : Chronic Kidney Disease Prediction
Author  : Utkrisht Patel
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer


def _resolve_target_column(df, target_column):
    if target_column in df.columns:
        return target_column

    for candidate in ["class", "ckd_diagnosis", "target", "label"]:
        if candidate in df.columns:
            return candidate

    raise KeyError(
        f"Target column '{target_column}' not found. Available columns: {list(df.columns)}"
    )


def preprocess_data(df, target_column):

    print("\n========== PREPROCESSING ==========")

    target_column = _resolve_target_column(df, target_column)

    # -----------------------------------
    # Remove Duplicate Records
    # -----------------------------------

    df = df.drop_duplicates()

    print("Duplicates Removed")

    # -----------------------------------
    # Encode Categorical Columns
    # -----------------------------------

    label_encoders = {}

    for col in df.columns:

        if df[col].dtype == "object":

            encoder = LabelEncoder()

            df[col] = encoder.fit_transform(df[col].astype(str))

            label_encoders[col] = encoder

    print("Categorical Features Encoded")

    # -----------------------------------
    # Split Features and Target
    # -----------------------------------

    X = df.drop(columns=[target_column])

    y = df[target_column]

    # -----------------------------------
    # Handle Missing Values
    # -----------------------------------

    imputer = SimpleImputer(strategy="median")

    X = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )

    print("Missing Values Filled")

    # -----------------------------------
    # Train Test Split
    # -----------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("Train Test Split Completed")

    print("Training Samples :", X_train.shape[0])

    print("Testing Samples  :", X_test.shape[0])

    print("===================================\n")

    return X_train, X_test, y_train, y_test