# Telecom Customer Churn Analysis & Segmentation

End-to-end machine learning project on a telecom dataset (Egypt): predicting customer churn, estimating monthly bills, segmenting customers, and finding service bundles to cross-sell.

## Project Overview
| Stage | What was done |
|---|---|
| EDA & Cleaning | Merged customers and usage tables, imputed missing values (median/mode), capped outliers at the 99th percentile |
| Regression | Predicted `monthly_bill_egp` with simple and multiple Linear Regression (R², RMSE, MAE) |
| Churn Classification | Compared Logistic Regression, SVM, Random Forest, KNN, Naive Bayes, Decision Tree and XGBoost using stratified 5-fold CV and F1 |
| Tuning | `RandomizedSearchCV` for SVM and XGBoost; decision-threshold tuning (0.35) to improve churn recall |
| Business Cost | Compared models by cost of missed churners (FN) vs. unnecessary offers (FP) |
| Clustering | K-Means, Hierarchical (Ward) and DBSCAN with PCA visualisation and segment profiling |
| Association Rules | Apriori on service transactions with actionable offers based on support, confidence and lift |

## Key Takeaways
- About 1 in 4 customers churn (class imbalance), so F1 and recall are used instead of accuracy.
- Premium plans and early-tenure customers show the highest churn.
- Lowering the XGBoost threshold to 0.35 raised churn recall substantially at a small precision cost.
- Adding cluster labels as a feature did not improve ROC-AUC, since the clusters are built from the same behavioural features.

## Repository Structure
```
├── telecom_churn_analysis.ipynb
├── data/
│   ├── customers - customers.csv
│   ├── usage_behavior - usage_behavior.csv
│   └── service_transactions - service_transactions.csv
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook telecom_churn_analysis.ipynb
```
Make sure the CSV files are in the path the notebook reads (or update the paths in the first cells).

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, SciPy, mlxtend.

## Author
Heba — [GitHub](https://github.com/HebaKI-Mathe)
