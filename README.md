# Q2 – Titanic Survival Prediction (Logistic Regression)

## Overview
Predicts whether a Titanic passenger **survived** (1) or not (0) using Logistic Regression.

## Files
| File | Description |
|------|-------------|
| `ML-Q2-LRTS.ipynb` | Jupyter notebook with the full workflow |
| `Titanic-Dataset.csv` | Titanic passenger dataset (891 rows, 12 columns) |

## Workflow
1. Import libraries and load the dataset
2. Fill missing `Age` (median) and `Embarked` (mode)
3. Drop `PassengerId`, `Name`, `Ticket`, `Cabin`
4. Encode `Sex` and `Embarked`
5. EDA: class distribution, Sex/Pclass vs survival, correlation heatmap
6. 80/20 train-test split (`random_state=42`) and `StandardScaler`
7. Train `LogisticRegression`, predict
8. Evaluate: confusion matrix, accuracy, precision, recall, F1, classification report
9. Train vs test accuracy (over/underfitting check)
10. Predict a new passenger and write the conclusion

## Requirements
Python 3.8+, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`

```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to run
Keep the notebook and CSV in the same folder, then run:
```
jupyter notebook ML-Q2-LRTS.ipynb
```
