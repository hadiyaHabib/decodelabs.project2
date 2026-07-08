"""
utils.py
--------
Shared plotting and metric helpers used by train.py and evaluate.py.
"""

import os
import matplotlib
matplotlib.use("Agg")  # safe for headless / script execution
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                              roc_curve, precision_recall_curve, ConfusionMatrixDisplay)

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def evaluate_and_plot(name: str, model, X_test, y_test, save_prefix: str = None):
    """Print Precision/Recall/F1/ROC-AUC and save confusion matrix + ROC + PR curve plots.

    Never reports plain Accuracy — this dataset is highly imbalanced, so
    Accuracy alone is a misleading metric.
    """
    save_prefix = save_prefix or name.lower().replace(" ", "_")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"]).plot(
        ax=axes[0], colorbar=False
    )
    axes[0].set_title(f"{name} — Confusion Matrix")

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[1].plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="#E74C3C")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"{name} — ROC Curve")
    axes[1].legend()

    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    axes[2].plot(rec, prec, color="#2E86AB")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_title(f"{name} — Precision-Recall Curve")

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, f"{save_prefix}_evaluation.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[utils] Saved evaluation plot to '{out_path}'")

    return auc
