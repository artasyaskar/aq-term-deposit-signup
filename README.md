# aq-term-deposit-signup

Binary classification model to predict the probability that a customer will subscribe to a term deposit.

## Problem

Given customer and campaign attributes, predict the probability of `target = 1` (customer subscribes to a term deposit). The competition uses ROC AUC as the evaluation metric and requires probabilistic predictions.

## Project Structure

```text
src/
    __init__.py
    data_loader.py
    train.py
    inference.py
    utils.py
notebooks/
    eda.ipynb
models/
submissions/
requirements.txt
README.md
```

## Approach

- Treat all 19 feature columns as categorical / discrete integer inputs.
- Exclude the `id` column from all models; it is never used as a feature.
- Use **StratifiedKFold (5 folds)** to preserve class balance in each split.
- Evaluate several models:
  - Logistic Regression
  - RandomForestClassifier
  - XGBoost (XGBClassifier)
  - LightGBM (LGBMClassifier)
  - CatBoost (CatBoostClassifier, if installed)
- Use out-of-fold (OOF) predictions to estimate generalisation ROC AUC for each model.
- Build a **soft-voting ensemble** by averaging probabilities from the top models.
- Perform **RandomizedSearchCV** hyperparameter tuning for the best gradient boosting model (XGBoost or LightGBM), optimising:
  - learning_rate
  - max_depth
  - n_estimators
  - subsample
  - colsample_bytree
- Generate and save a feature importance plot for the best tree-based model in `models/`.
- Retrain the selected final model (or ensemble) on the **full training data** and generate predictions for `test.csv`.

## Models and CV Performance

Training is performed via `src/train.py`, which will:

- Print per-fold ROC AUC for each model.
- Print mean OOF ROC AUC for each model.
- Print ensemble OOF ROC AUC.
- Print tuned gradient boosting model ROC AUC (if tuning is executed).
- Select the final model based on OOF ROC AUC (best among:
  - best single baseline model,
  - tuned gradient boosting model,
  - top-models ensemble).

After running training, record the final CV ROC AUC here (example placeholder):

- **Final selected model**: _to be filled after training_
- **Best CV ROC AUC**: _to be filled, e.g. 0.92xx_

## Reproducibility

- `random_state=42` is used consistently across models and cross-validation.
- All dependencies are specified in `requirements.txt`.
- The final trained model is saved as `models/best_model.joblib`.

## How to Run

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run training (from the project root):

   ```bash
   python -m src.train
   ```

   This will:
   - Load `data/train.csv` and `data/test.csv`.
   - Run 5-fold StratifiedKFold CV for all models.
   - Run RandomizedSearchCV on the best gradient boosting model (XGBoost or LightGBM).
   - Train the chosen final model on full data.
   - Save the trained model to `models/best_model.joblib`.
   - Save a feature importance PNG into `models/`.
   - Generate `submissions/submission.csv`.

4. (Optional) Run inference separately using the saved model:

   ```python
   from src.inference import predict_test

   df_submission = predict_test()
   ```

## Submission Format

The submission CSV created at `submissions/submission.csv` has exactly two columns:

- `id` (copied from `test.csv`)
- `target` (predicted probability in [0, 1])

No index column or extra columns are included.

## Notes

- The pipeline is designed to avoid target leakage and never trains on the test data.
- All predictions remain probabilistic; no thresholding to 0/1 is performed.
- The primary optimisation target is **ROC AUC**.
