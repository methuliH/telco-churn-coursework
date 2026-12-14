# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). This project predicts whether a telecom customer will churn, treating it as a binary classification problem on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Contents

| Path | Description |
|---|---|
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | The dataset (7,043 customers, 21 columns) |
| `notebooks/Task_01.ipynb` | Full analysis: exploratory data analysis (sections 1–9) and classification models (sections 10–19) |

## What the notebook does

1. **Exploratory data analysis:** data quality checks (including the blank `TotalCharges` values), class balance, distributions of the numeric features, churn rate by category and by tenure band, and a correlation matrix.
2. **Preprocessing:** one-hot encoding, standardisation and a stratified 80/20 split, all inside a scikit-learn `Pipeline`.
3. **Models:** K-Nearest Neighbours, Logistic Regression and Random Forest, each under two settings:
   - **A:** default hyperparameters
   - **B:** tuned with `GridSearchCV` (stratified 5-fold CV, F1 scoring)
4. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on the test set, plus confusion matrices, ROC curves and feature importances.

## Results (test set, tuned models)

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| KNN | 0.575 | 0.588 | 0.832 |
| Logistic Regression | 0.778 | 0.615 | 0.837 |
| Random Forest | 0.773 | 0.640 | 0.845 |

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook notebooks/Task_01.ipynb
```

The notebook loads the dataset from this repository's raw GitHub URL, so it also runs in Google Colab with no setup. All random seeds are fixed (`RANDOM_STATE = 42`), so re-running it gives the same results.
