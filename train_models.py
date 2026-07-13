"""
=============================================================
Train Machine Learning Models
Project : Chronic Kidney Disease Prediction
Author  : Utkrisht Patel
=============================================================
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


def train_all_models(X_train, y_train):

    models = {}

    models["Logistic Regression"] = LogisticRegression(max_iter=1000)
    models["Decision Tree"] = DecisionTreeClassifier(random_state=42)
    models["Random Forest"] = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    models["Extra Trees"] = ExtraTreesClassifier(
        n_estimators=200,
        random_state=42
    )
    models["Gradient Boosting"] = GradientBoostingClassifier(
        random_state=42
    )
    models["AdaBoost"] = AdaBoostClassifier(random_state=42)
    models["KNN"] = KNeighborsClassifier()
    models["Naive Bayes"] = GaussianNB()

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            eval_metric='logloss'
        )
    else:
        print("XGBoost is not installed. Skipping XGBoost model.")

    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(random_state=42)
    else:
        print("LightGBM is not installed. Skipping LightGBM model.")

    if CatBoostClassifier is not None:
        models["CatBoost"] = CatBoostClassifier(
            verbose=0,
            random_state=42
        )
    else:
        print("CatBoost is not installed. Skipping CatBoost model.")

    trained_models = {}

    print("\n========== TRAINING MODELS ==========\n")

    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_train, y_train)

        trained_models[name] = model

    if not trained_models:
        raise RuntimeError("No machine learning models were available to train.")

    print("\nAll Available Models Trained Successfully.\n")

    return trained_models