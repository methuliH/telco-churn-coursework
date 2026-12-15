# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). This project predicts whether a telecom customer will churn, treating it as a binary classification problem on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Repository structure

| Path | Description |
|---|---|
| `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | The original dataset (7,043 customers, 21 columns) |
| `data/processed/telco_churn_clean.csv` | Cleaned dataset written by notebook 01 and read by notebook 02 |
| `notebooks/01_corpus_preparation_eda.ipynb` | Task 1: data quality checks, cleaning and exploratory data analysis |
| `notebooks/02_modelling_evaluation.ipynb` | Task 2: preprocessing, KNN / Logistic Regression / Random Forest, tuning and evaluation |
| `requirements.txt` | Python packages used |

## Notebook 01: corpus preparation and EDA

Data quality checks (including the blank `TotalCharges` values), class balance, distributions of the numeric features, churn rate by category and by tenure band, and a correlation matrix. It ends by saving the cleaned dataset.

## Notebook 02: modelling and evaluation

1. **Preprocessing:** one-hot encoding, standardisation and a stratified 80/20 split, all inside a scikit-learn `Pipeline`.
2. **Models:** K-Nearest Neighbours, Logistic Regression and Random Forest, each under two settings:
   - **A:** default hyperparameters
   - **B:** tuned with `GridSearchCV` (stratified 5-fold CV, F1 scoring)
3. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on the test set, plus confusion matrices, ROC curves, feature importances and a with/without PCA comparison.

### Results (test set, tuned models)

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| KNN | 0.575 | 0.588 | 0.832 |
| Logistic Regression | 0.778 | 0.615 | 0.837 |
| Random Forest | 0.773 | 0.640 | 0.845 |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `notebooks/01_corpus_preparation_eda.ipynb` first, then `notebooks/02_modelling_evaluation.ipynb`. Each notebook uses the local files when the repository is cloned and otherwise downloads them from GitHub, so they also run in Google Colab with no setup. All random seeds are fixed (`RANDOM_STATE = 42`), so re-running gives the same results.
