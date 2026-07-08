"""
evaluate.py
-----------
Loads the saved best model (models/best_model.joblib) and evaluates it on a
freshly split, untouched test set. Reports Precision, Recall, F1, and
ROC-AUC — never plain Accuracy — and saves plots to reports/figures/.

Usage:
    python src/evaluate.py
"""

import os
import joblib
from sklearn.model_selection import train_test_split

try:
    from src.data_loader import load_data
    from src.utils import evaluate_and_plot
except ImportError:
    from data_loader import load_data
    from utils import evaluate_and_plot

RANDOM_STATE = 42
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.joblib")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at '{MODEL_PATH}'. Run `python src/train.py` first."
        )

    model = joblib.load(MODEL_PATH)
    print(f"[evaluate] Loaded model from '{MODEL_PATH}'")

    df = load_data()
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Same split logic as train.py, so the test set matches (same random_state)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    evaluate_and_plot("Best Model", model, X_test, y_test, save_prefix="best_model")


if __name__ == "__main__":
    main()
