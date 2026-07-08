"""
data_loader.py
--------------
Loads the real credit card fraud dataset if present at data/creditcard.csv.
Otherwise, generates a synthetic dataset with the same class imbalance
(~0.17% fraud) so the rest of the pipeline can still run end-to-end.
"""

import os
import numpy as np
import pandas as pd

RANDOM_STATE = 42
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")


def load_data(path: str = DATA_PATH, n_samples: int = 20000) -> pd.DataFrame:
    """Load the real dataset, or fall back to a synthetic one.

    Parameters
    ----------
    path : str
        Path to creditcard.csv.
    n_samples : int
        Number of rows to generate if falling back to synthetic data.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature columns and a binary `Class` target
        (1 = fraud, 0 = legitimate).
    """
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"[data_loader] Loaded real dataset from '{path}': {df.shape}")
        return df

    print(f"[data_loader] '{path}' not found -> generating synthetic dataset "
          f"with the same ~0.17% class imbalance.")
    return _generate_synthetic_data(n_samples)


def _generate_synthetic_data(n_samples: int = 20000, n_features: int = 10,
                              fraud_rate: float = 0.0017,
                              random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic imbalanced transaction dataset for demo/testing."""
    rng = np.random.default_rng(random_state)

    n_fraud = max(int(n_samples * fraud_rate), 30)
    n_legit = n_samples - n_fraud

    # Legitimate transactions: tight cluster around 0
    X_legit = rng.normal(0, 1, (n_legit, n_features))
    # Fraudulent transactions: shifted + wider spread (mimics anomalous behaviour)
    X_fraud = rng.normal(3.0, 1.8, (n_fraud, n_features))

    X = np.vstack([X_legit, X_fraud])
    y = np.array([0] * n_legit + [1] * n_fraud)

    cols = [f"V{i + 1}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["Amount"] = np.abs(np.concatenate([
        rng.normal(60, 40, n_legit),
        rng.normal(280, 150, n_fraud),  # fraud tends to involve larger amounts here
    ]))
    df["Time"] = np.sort(rng.uniform(0, 172792, n_samples))
    df["Class"] = y

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    print(f"[data_loader] Synthetic dataset created: {df.shape}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df["Class"].value_counts(normalize=True) * 100)
