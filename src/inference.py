from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import get_test_features, load_test
from .utils import MODELS_DIR, load_model


def load_best_model(model_filename: str = "best_model.joblib"):
    """Load the trained best model from disk."""
    return load_model(model_filename)


def predict_test(
    model_filename: str = "best_model.joblib",
    test_path: str | None = None,
) -> pd.DataFrame:
    """Run inference on test.csv and return a dataframe with id and target.

    This function mirrors the submission file format but does not write to disk.
    """
    if test_path is None:
        test_df = load_test()
    else:
        test_df = pd.read_csv(test_path)

    ids, X_test = get_test_features(test_df)
    model = load_best_model(model_filename)

    preds = model.predict_proba(X_test)[:, 1]
    result = pd.DataFrame({"id": ids, "target": preds.astype(float)})
    return result
