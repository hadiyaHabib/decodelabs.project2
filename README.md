# Dataset

This project uses the **Credit Card Fraud Detection** dataset published by the
Machine Learning Group at ULB (Université Libre de Bruxelles):

🔗 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- 284,807 transactions made by European cardholders in September 2013
- Only 492 are fraudulent (~0.17%)
- Features `V1`–`V28` are PCA-transformed (anonymized); `Time` and `Amount`
  are the only untransformed features
- Target column: `Class` (1 = fraud, 0 = legitimate)

## How to get it

1. Download `creditcard.csv` from the Kaggle link above (requires a free
   Kaggle account).
2. Place the file in this `data/` folder:

   ```
   data/creditcard.csv
   ```

3. Run any script or notebook as usual — they automatically detect and load
   this file.

## No dataset? No problem.

If `data/creditcard.csv` is not found, every script in this repo automatically
falls back to a **synthetic dataset** with the same ~0.17% class imbalance, so
the full pipeline (EDA, SMOTE, training, evaluation) still runs end-to-end —
useful for testing the code or running a quick demo without downloading
anything.

> **Note:** `creditcard.csv` is intentionally excluded from version control
> (see `.gitignore`) since it's ~150MB and shouldn't be committed to GitHub.
