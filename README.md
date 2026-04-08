Telecom Customer Churn Prediction



&#x20;Business Problem

A telecom company loses thousands of subscribers monthly.

Acquiring new customers costs 5-7x more than retaining

existing ones. This project builds a machine learning system

to identify high-risk customers before they churn —

enabling proactive retention strategies.



&#x20;Dataset

\- \*\*Source\*\*: IBM Telco Customer Churn (Kaggle)

\- \*\*Size\*\*: 7,043 customers × 21 features

\- \*\*Target\*\*: Churn (Yes/No → 1/0)



&#x20;Project Pipeline

Data Cleaning → EDA → Feature Engineering

→ Modeling → SHAP Explainability → Business Insights



Feature Engineering

\- Created `ChargesPerTenure` — value perception metric

\- Created `IsNewCustomer` — first 12 months flag

\- Created `IsLoyalCustomer` — beyond 24 months flag

\- Created `TotalServices` — engagement score



&#x20;Models Trained

| Model | ROC-AUC | Recall | F1-Score |

|---|---|---|---|

| Logistic Regression | 0.8290 | 0.6711 | 0.5892 |

| Random Forest | 0.8208 | 0.6310 | 0.5871 |

| XGBoost | 0.8141 | 0.6444 | 0.5828 |



&#x20;Best Model

\*\*Logistic Regression\*\* — ROC-AUC: 0.8290



&#x20;SHAP Explainability

Top churn drivers identified:

1\. TotalServices — multi-service customers at risk

2\. MonthlyCharges — high bills drive churn

3\. InternetService\_Fiber — fiber users churn more

4\. tenure — new customers most vulnerable

5\. PaymentMethod — electronic check users at risk



&#x20;Business Recommendations

1\. Convert month-to-month customers to annual contracts

2\. Create onboarding program for first 12 months

3\. Introduce bundle pricing for multi-service customers

4\. Proactively target 251 high-risk customers monthly

5\. Review fiber optic pricing strategy



&#x20;Estimated Business Impact

\- Model catches 251 churners per month

\- Retention cost: $50 vs Acquisition cost: $300

\- \*\*Estimated monthly savings: $62,750\*\*

\- \*\*Estimated annual savings: \~$753,000\*\*



&#x20; Tech Stack

Python • Pandas • NumPy • Scikit-learn

XGBoost • SHAP • Matplotlib • Seaborn

imbalanced-learn (SMOTE)



&#x20;Project Structure

telecom-churn-prediction/

├── Data/

│   └── WA\_Fn-UseC\_-Telco-Customer-Churn.csv

├── Notebook/

│   └── 01\_EDA.ipynb

├── output/

│   ├── churn\_distribution.png

│   ├── confusion\_matrix.png

│   ├── contract\_tenure.png

│   ├── model\_comparison.png

│   ├── shap\_summary.png

│   └── models/

│       ├── churn\_model.pkl

│       └── scaler.pkl

└── README.md



&#x20;How to Run

```bash

&#x20;Install dependencies

pip install pandas numpy scikit-learn xgboost shap

pip install imbalanced-learn matplotlib seaborn



&#x20;Run notebook

jupyter notebook Notebook/01\_EDA.ipynb

```



&#x20;Author

\*\*Suveda Ravichandran\*\* — Data Scientist

\[GitHub](https://github.com/suvedaravichandran)

