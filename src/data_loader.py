from pathlib import Path
from typing import Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def load_train(path: Path | None = None) -> pd.DataFrame:
    """Load training data from CSV.

    Parameters
    ----------
    path : Path | None
        Optional custom path to the training CSV. If None, uses DATA_DIR/train.csv.

    Returns
    -------
    pd.DataFrame
        Loaded training dataframe.
    """
    csv_path = path or (DATA_DIR / "train.csv")
    df = pd.read_csv(csv_path)
    return df


def load_test(path: Path | None = None) -> pd.DataFrame:
    """Load test data from CSV.

    Parameters
    ----------
    path : Path | None
        Optional custom path to the test CSV. If None, uses DATA_DIR/test.csv.

    Returns
    -------
    pd.DataFrame
        Loaded test dataframe.
    """
    csv_path = path or (DATA_DIR / "test.csv")
    df = pd.read_csv(csv_path)
    return df


def get_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into feature matrix X and target vector y.

    Assumes presence of columns 'id' and 'target'. The 'id' column is never used as a feature.

    Parameters
    ----------
    df : pd.DataFrame
        Training dataframe with 'id' and 'target' columns.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (19 categorical integer features).
    y : pd.Series
        Target labels (binary, 0/1).
    """
    if "id" not in df.columns or "target" not in df.columns:
        raise ValueError("DataFrame must contain 'id' and 'target' columns.")

    feature_cols = [c for c in df.columns if c not in {"id", "target"}]
    X = df[feature_cols].copy()
    y = df["target"].astype(int).copy()
    return X, y


def get_test_features(df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    """Extract test features and ids.

    Parameters
    ----------
    df : pd.DataFrame
        Test dataframe with 'id' column.

    Returns
    -------
    ids : pd.Series
        Identifier column.
    X_test : pd.DataFrame
        Test feature matrix (19 categorical integer features).
    """
    if "id" not in df.columns:
        raise ValueError("Test DataFrame must contain 'id' column.")

    feature_cols = [c for c in df.columns if c != "id"]
    ids = df["id"].copy()
    X_test = df[feature_cols].copy()
    return ids, X_test
