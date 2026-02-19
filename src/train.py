from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .data_loader import get_features_and_target, load_test, load_train, get_test_features
from .utils import (
    EnsembleModel,
    PROJECT_ROOT,
    MODELS_DIR,
    compute_roc_auc,
    create_submission,
    get_stratified_kfold,
    plot_feature_importance,
    print_class_distribution,
    check_missing_values,
    save_model,
    set_seed,
)


def get_base_models(random_state: int = 42) -> Dict[str, object]:
    """Instantiate baseline models with reasonable defaults for small data."""
    models: Dict[str, object] = {}

    models["logreg"] = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="liblinear",
        max_iter=1000,
        random_state=random_state,
    )

    models["rf"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=random_state,
    )

    models["xgb"] = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )

    models["lgbm"] = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        n_jobs=-1,
        random_state=random_state,
    )

    models["catboost"] = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=4,
        loss_function="Logloss",
        eval_metric="AUC",
        subsample=0.8,
        random_seed=random_state,
        verbose=False,
    )

    return models


def cross_validate_model(
    name: str,
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[np.ndarray, float]:
    """Run StratifiedKFold CV, returning OOF predictions and overall ROC AUC."""
    oof_pred = np.zeros(len(X), dtype=float)

    print(f"\n===== CV for model: {name} =====")
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        if name in {"xgb", "lgbm", "catboost"}:
            # Gradient boosting models with early stopping
            if name == "xgb":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_valid, y_valid)],
                    verbose=False,
                    early_stopping_rounds=50,
                )
            elif name == "lgbm":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_valid, y_valid)],
                    eval_metric="auc",
                    callbacks=None,
                )
            elif name == "catboost":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=(X_valid, y_valid),
                    use_best_model=True,
                )
        else:
            model.fit(X_train, y_train)

        y_valid_pred = model.predict_proba(X_valid)[:, 1]
        fold_auc = roc_auc_score(y_valid, y_valid_pred)
        print(f"Fold {fold} ROC AUC: {fold_auc:.5f}")
        oof_pred[valid_idx] = y_valid_pred

    cv_auc = compute_roc_auc(y, oof_pred)
    print(f"OOF ROC AUC for {name}: {cv_auc:.5f}")
    return oof_pred, cv_auc


def tune_gradient_boosting_model(
    name: str,
    base_model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    n_iter: int = 20,
    random_state: int = 42,
):
    """Randomized search over key hyperparameters for XGBoost/LightGBM.

    Tunes learning_rate, max_depth, n_estimators, subsample, colsample_bytree.
    """
    print(f"\n===== Hyperparameter tuning for {name} =====")

    if name == "xgb":
        param_distributions = {
            "n_estimators": [200, 300, 400, 500, 800],
            "learning_rate": [0.01, 0.02, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    elif name == "lgbm":
        param_distributions = {
            "n_estimators": [200, 300, 400, 500, 800],
            "learning_rate": [0.01, 0.02, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5, -1],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    else:
        print("Hyperparameter tuning is implemented only for xgb and lgbm.")
        return base_model, None

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        verbose=1,
        n_jobs=-1,
        random_state=random_state,
        refit=True,
    )

    search.fit(X, y)
    print(f"Best params for {name}: {search.best_params_}")
    print(f"Best CV ROC AUC for {name}: {search.best_score_:.5f}")

    return search.best_estimator_, float(search.best_score_)


def main() -> None:
    set_seed(42)

    # Load data
    train_df = load_train()
    test_df = load_test()

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    # Basic checks
    check_missing_values(train_df, name="train")
    check_missing_values(test_df, name="test")

    X, y = get_features_and_target(train_df)
    ids_test, X_test = get_test_features(test_df)

    print("\nFeature columns (treated as categorical integers):")
    print(list(X.columns))

    print("\nClass distribution in training data:")
    print_class_distribution(y)

    cv = get_stratified_kfold(n_splits=5, random_state=42)

    base_models = get_base_models(random_state=42)
    oof_preds: Dict[str, np.ndarray] = {}
    cv_scores: Dict[str, float] = {}

    # Cross-validate each model and store OOF predictions
    for name, model in base_models.items():
        oof_pred, cv_auc = cross_validate_model(name, model, X, y, cv)
        oof_preds[name] = oof_pred
        cv_scores[name] = cv_auc

    print("\n===== CV Summary =====")
    for name, score in sorted(cv_scores.items(), key=lambda x: x[1], reverse=True):
        print(f"{name}: ROC AUC = {score:.5f}")

    # Ensembling: select top 3 models by CV score
    sorted_models = sorted(cv_scores.items(), key=lambda x: x[1], reverse=True)
    top_model_names = [name for name, _ in sorted_models[:3]]
    print(f"\nTop models selected for ensemble: {top_model_names}")

    # Compute OOF ensemble ROC AUC
    ensemble_oof = np.zeros(len(y), dtype=float)
    for name in top_model_names:
        ensemble_oof += oof_preds[name]
    ensemble_oof /= len(top_model_names)

    ensemble_auc = compute_roc_auc(y, ensemble_oof)
    print(f"Ensemble (top {len(top_model_names)}) OOF ROC AUC: {ensemble_auc:.5f}")

    # Determine best individual model
    best_single_name, best_single_score = max(cv_scores.items(), key=lambda x: x[1])

    # Hyperparameter tuning for the best gradient boosting model among xgb/lgbm
    gb_candidates = {k: v for k, v in base_models.items() if k in {"xgb", "lgbm"}}
    tuned_model_name = None
    tuned_model = None
    tuned_score = None

    if gb_candidates:
        best_gb_name = max(
            ((name, cv_scores[name]) for name in gb_candidates.keys()),
            key=lambda x: x[1],
        )[0]
        tuned_model, tuned_score = tune_gradient_boosting_model(
            best_gb_name, gb_candidates[best_gb_name], X, y, cv
        )
        tuned_model_name = best_gb_name

    # Decide final model based on scores
    candidates: List[Tuple[str, float]] = [(best_single_name, best_single_score)]
    candidates.append(("ensemble", ensemble_auc))
    if tuned_score is not None:
        candidates.append((f"tuned_{tuned_model_name}", tuned_score))

    final_model_name, final_cv_score = max(candidates, key=lambda x: x[1])
    print("\n===== Model Selection =====")
    print("Candidates (name -> ROC AUC):")
    for name, score in candidates:
        print(f"{name}: {score:.5f}")
    print(f"\nSelected final model: {final_model_name} with CV ROC AUC = {final_cv_score:.5f}")

    # Train final model on FULL training data
    feature_names = list(X.columns)

    # Decide what to train and save
    if final_model_name == "ensemble":
        # Refit top models on full data and create ensemble
        final_models = []
        for name in top_model_names:
            base_model = base_models[name]
            base_model.fit(X, y)
            final_models.append(base_model)
        final_model = EnsembleModel(models=final_models)
    elif final_model_name.startswith("tuned_") and tuned_model is not None:
        final_model = tuned_model
        final_model.fit(X, y)
    else:
        # Best single base model
        final_model = base_models[best_single_name]
        final_model.fit(X, y)

    # Save final model
    model_path = save_model(final_model, "best_model.joblib")

    # Feature importance using the best single tree-based model
    tree_order = ["xgb", "lgbm", "catboost", "rf"]
    best_tree_model = None
    best_tree_name = None
    for name in tree_order:
        if name in cv_scores:
            best_tree_model = base_models[name]
            best_tree_model.fit(X, y)
            best_tree_name = name
            break

    if best_tree_model is not None:
        fi_path = MODELS_DIR / f"feature_importance_{best_tree_name}.png"
        plot_feature_importance(
            best_tree_model,
            feature_names=feature_names,
            title=f"Feature Importances - {best_tree_name}",
            save_path=fi_path,
        )

    # Generate predictions for test set and create submission
    test_preds = final_model.predict_proba(X_test)[:, 1]
    submission_path = create_submission(ids_test, test_preds, filename="submission.csv")

    print("\n===== Training Completed =====")
    print(f"Best CV ROC AUC: {final_cv_score:.5f}")
    print(f"Final model selected: {final_model_name}")
    print(f"Model saved to: {model_path}")
    print(f"Submission file created at: {submission_path}")


if __name__ == "__main__":
    main()
