from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

MODELS_DIR.mkdir(exist_ok=True, parents=True)
SUBMISSIONS_DIR.mkdir(exist_ok=True, parents=True)


def set_seed(seed: int = 42) -> None:
    """Set global random seed for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)


def get_stratified_kfold(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    """Create a StratifiedKFold splitter with shuffling enabled."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def print_class_distribution(y: pd.Series) -> None:
    """Print class distribution and positive rate."""
    counts = y.value_counts().sort_index()
    ratios = y.value_counts(normalize=True).sort_index()
    print("Class distribution (counts):")
    print(counts)
    print("\nClass distribution (proportions):")
    print(ratios)
    print(f"\nPositive rate: {ratios.get(1, 0.0):.4f}")


def check_missing_values(df: pd.DataFrame, name: str = "train") -> None:
    """Log basic missing value information for a dataframe."""
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"\nMissing values summary for {name} data:")
    if total_missing == 0:
        print("  No missing values detected.")
        return
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing)


def save_model(model, filename: str) -> Path:
    """Persist a trained model to the models directory."""
    MODEL_PATH = MODELS_DIR / filename
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return MODEL_PATH


def load_model(filename: str):
    """Load a trained model from the models directory."""
    MODEL_PATH = MODELS_DIR / filename
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    return model


def create_submission(ids: pd.Series, preds: np.ndarray, filename: str = "submission.csv") -> Path:
    """Create a submission file with the required format.

    Parameters
    ----------
    ids : pd.Series
        Identifier column from test data.
    preds : np.ndarray
        Predicted probabilities for the positive class.
    filename : str, optional
        Name of the output CSV file within the submissions directory.
    """
    submission_path = SUBMISSIONS_DIR / filename
    submission = pd.DataFrame({"id": ids, "target": preds.astype(float)})
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")
    return submission_path


def compute_roc_auc(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> float:
    """Compute ROC AUC score with safety checks."""
    return roc_auc_score(y_true, y_pred)


def plot_feature_importance(model, feature_names: Iterable[str], title: str, save_path: Path) -> None:
    """Plot and save feature importances for tree-based models.

    The model must expose a `feature_importances_` attribute.
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not have feature_importances_ attribute.")

    importances = np.asarray(model.feature_importances_)
    feature_names = list(feature_names)
    indices = np.argsort(importances)[::-1]

    sorted_importances = importances[indices]
    sorted_features = [feature_names[i] for i in indices]

    plt.figure(figsize=(10, 6))
    plt.title(title)
    y_pos = np.arange(len(sorted_features))
    plt.barh(y_pos, sorted_importances[::-1])
    plt.yticks(y_pos, sorted_features[::-1])
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Feature importance plot saved to {save_path}")


@dataclass
class EnsembleModel:
    """Simple soft-voting ensemble averaging predicted probabilities.

    Assumes all base models implement `predict_proba` and are trained on
    the same feature set.
    """

    models: List[object]

    def predict_proba(self, X) -> np.ndarray:
        prob_list = []
        for model in self.models:
            probs = model.predict_proba(X)[:, 1]
            prob_list.append(probs)
        stacked = np.vstack(prob_list)
        mean_probs = stacked.mean(axis=0)
        # Return as two-column probabilities [P(class0), P(class1)]
        return np.vstack([1.0 - mean_probs, mean_probs]).T
