import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from preprocessing import preprocess_data
from train_models import train_all_models


class TrainModelsImportTest(unittest.TestCase):
    def test_train_all_models_is_available(self):
        self.assertTrue(callable(train_all_models))

    def test_preprocess_data_falls_back_to_dataset_target_column(self):
        df = pd.DataFrame({
            "age": [40, 50, 60, 70, 80, 90],
            "gender": ["Male", "Female", "Male", "Female", "Male", "Female"],
            "ckd_diagnosis": ["CKD", "No CKD", "CKD", "No CKD", "CKD", "No CKD"],
        })

        X_train, X_test, y_train, y_test = preprocess_data(df, "class")

        self.assertEqual(X_train.shape[0] + X_test.shape[0], 6)
        self.assertEqual(len(y_train) + len(y_test), 6)


if __name__ == "__main__":
    unittest.main()
