"""
train.py
--------
Trains and tunes two leak-free fraud-detection pipelines (Logistic Regression
and Random Forest) using imblearn's Pipeline + SMOTE + GridSearchCV, then
saves the best-performing model to models/best_model.joblib.

Zero-Leakage Protocol:
1. Split BEFORE any resampling or scaling.
2. Use imblearn.pipeline.Pipeline so SMOTE only ever touches the training fold.
3. Tune preprocessing + model hyperparameters together inside GridSearchCV.
4. Evaluate only with Precision, Recall, F1, ROC-AUC (never plain Accuracy).

Usage:
    python src/train.py
"""

import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

try:
    from src.data_loader import load_data
    from src.utils import evaluate_and_plot
except ImportError:  # allow running as `python train.py` from inside src/
    from data_loader import load_data
    from utils import evaluate_and_plot

RANDOM_STATE = 42
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def build_pipelines():
    """Build the Logistic Regression and Random Forest leak-free pipelines."""
    pipe_lr = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    pipe_rf = ImbPipeline(steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
    ])

    return pipe_lr, pipe_rf


def get_param_grids():
    param_grid_lr = {
        "smote__k_neighbors": [3, 5],
        "classifier__C": [0.01, 0.1, 1.0, 10],
    }
    param_grid_rf = {
        "smote__k_neighbors": [3, 5],
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [10, 20, None],
    }
    return param_grid_lr, param_grid_rf


def main():
    # 1. Load data
    df = load_data()
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # 2. Split BEFORE any resampling/scaling — stratified to preserve fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, fraud rate: {y_train.mean() * 100:.3f}%")
    print(f"Test : {X_test.shape}, fraud rate: {y_test.mean() * 100:.3f}%")

    # 3. Build pipelines + param grids
    pipe_lr, pipe_rf = build_pipelines()
    param_grid_lr, param_grid_rf = get_param_grids()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 4. Tune Logistic Regression
    print("\n[train] Tuning Logistic Regression...")
    grid_lr = GridSearchCV(pipe_lr, param_grid_lr, scoring="roc_auc", cv=cv, n_jobs=1)
    grid_lr.fit(X_train, y_train)
    print(f"Best LR params: {grid_lr.best_params_}  (CV ROC-AUC: {grid_lr.best_score_:.4f})")

    # 5. Tune Random Forest
    print("\n[train] Tuning Random Forest...")
    grid_rf = GridSearchCV(pipe_rf, param_grid_rf, scoring="roc_auc", cv=cv, n_jobs=1)
    grid_rf.fit(X_train, y_train)
    print(f"Best RF params: {grid_rf.best_params_}  (CV ROC-AUC: {grid_rf.best_score_:.4f})")

    # 6. Evaluate both on the untouched test set
    auc_lr = evaluate_and_plot("Logistic Regression", grid_lr.best_estimator_, X_test, y_test)
    auc_rf = evaluate_and_plot("Random Forest", grid_rf.best_estimator_, X_test, y_test)

    # 7. Save the best model
    if auc_rf >= auc_lr:
        best_name, best_model, best_auc = "Random Forest", grid_rf.best_estimator_, auc_rf
    else:
        best_name, best_model, best_auc = "Logistic Regression", grid_lr.best_estimator_, auc_lr

    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"\n[train] Best model: {best_name} (Test ROC-AUC: {best_auc:.4f})")
    print(f"[train] Saved to '{model_path}'")


if __name__ == "__main__":
    main()
