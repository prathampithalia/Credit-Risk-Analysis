# Credit Risk Analysis

## Problem Statement

> **Can we build a machine learning model that accurately predicts the credit risk (good/bad) of a loan applicant based on their demographic and financial attributes?**

Banks lose billions of dollars annually due to loan defaults. The challenge is two-fold:
1. **Identifying risky borrowers** before approving a loan.
2. **Not unfairly rejecting good borrowers** who just look risky on paper.

This project attempts to solve that problem by training multiple classification models, comparing their performance, and identifying the key financial indicators that drive credit risk.

---

## Dataset Overview

- **Source:** German Credit Dataset (publicly available)
- **Size:** 1,000 applicants (raw) → 522 records after cleaning
- **Target Variable:** `Risk` — **`good`** (can repay) or **`bad`** (likely to default)

### Features Used

| Feature | Type | Description |
|---|---|---|
| `Age` | Numerical | Age of the applicant in years |
| `Sex` | Categorical | Gender (male / female) |
| `Job` | Ordinal | Job skill level (0 = unskilled, 3 = highly skilled) |
| `Housing` | Categorical | Housing type (own / rent / free) |
| `Saving accounts` | Categorical | Savings account balance level |
| `Checking account` | Categorical | Checking account balance level |
| `Credit amount` | Numerical | Loan amount requested (in DM) |
| `Duration` | Numerical | Loan duration in months |
| `Purpose` | Categorical | Reason for the loan (car, furniture, education, etc.) |

Job is encoded as a number (0–3):
- 0 = Unskilled and non-resident
- 1 = Unskilled and resident
- 2 = Skilled
- 3 = Highly skilled


---

## Tech Stack

| Tool | Purpose |
|---|---|
| **Python** | Core programming language |
| **Pandas / NumPy** | Data manipulation and preprocessing |
| **Matplotlib / Seaborn** | Exploratory Data Analysis (EDA) visualizations |
| **Scikit-learn** | Model training, evaluation, label encoding |
| **XGBoost** | Best-performing gradient boosting classifier |
| **Power BI** | Interactive dashboard for business insights |
| **Jupyter Notebook** | Development & experimentation environment |

---

## Methodology

### Step 1 — Data Collection & Understanding
Loaded `credit_data.csv` with 1,000 loan applicant records. Explored distributions, class balance, and correlations between features.

### Step 2 — Data Cleaning & Preprocessing
- **Missing values:** `Saving accounts` and `Checking account` had a significant number of `NA` values. These were imputed using the mode strategy (most frequent value per group).
- **Label Encoding:** Categorical features (`Sex`, `Housing`, `Saving accounts`, `Checking account`, `Purpose`) were encoded into numeric values.
- **Final dataset:** After cleaning, **522 records** were retained in `cleaned_credit_data.csv`.

### Step 3 — Exploratory Data Analysis (EDA)
Key insights discovered during EDA:
- **Younger applicants** (20–30 years) tend to take larger loans and have higher default rates.
- **Higher credit amounts** and **longer durations** are strongly associated with bad risk.
- Applicants with **"little" savings/checking accounts** are overrepresented in the "bad" risk category.
- **Housing type "free"** correlates with higher risk compared to "own".

### Step 4 — Model Training
Four classification models were trained and evaluated using **80/20 train-test split**:
- Decision Tree Classifier
- Random Forest Classifier
- Extra Trees Classifier
- **XGBoost Classifier**  *(Best performing)*

### Step 5 — Evaluation
Models were evaluated using:
- **Accuracy** — Overall correct predictions
- **ROC-AUC Score** — Ability to distinguish between good and bad risk
- **F1-Score (Weighted)** — Balance between precision and recall
- **Precision & Recall (Weighted)**

### Step 6 — Feature Importance
Used XGBoost's built-in feature importance to identify which features most influence the prediction.

### Step 7 — Power BI Dashboard
Built an interactive dashboard to present findings in a business-friendly format with filters, charts, and KPIs.

---

## Results & Outcomes

### Model Comparison

| Model | Accuracy | ROC-AUC | F1 (Weighted) | Precision | Recall |
|---|---|---|---|---|---|
| **XGBoost** | **64.76%** | **0.7141** | **0.648** | **0.649** | **0.648** |
| Random Forest | 64.76% | 0.6630 | 0.641 | 0.644 | 0.648 |
| Extra Trees | 61.90% | 0.6719 | 0.615 | 0.615 | 0.619 |
| Decision Tree | 55.24% | 0.5586 | 0.553 | 0.566 | 0.552 |

> **XGBoost gave best result** — XGBoost classifier is the best model for imbalanced classification problems like credit risk. A ROC-AUC of 0.71 means the model is significantly better than random guessing (0.5) at distinguishing risky from safe borrowers.

---

### Top Features Driving Credit Risk

| Rank | Feature | Importance Score |
|---|---|---|
| 1 | **Credit Amount** | 30.20% |
| 2 | **Age** | 22.17% |
| 3 | **Duration** | 20.73% |
| 4 | **Job** | 7.39% |
| 5 | **Checking Account** | 6.14% |
| 6 | **Housing** | 5.37% |
| 7 | **Saving Accounts** | 4.63% |
| 8 | **Sex** | 3.36% |

**Key Insight:** 

Credit Amount, Age, and Loan Duration — together account for over **73% of the prediction power**. This makes intuitive sense: how much you borrow, how long you take to repay it, and how old/experienced you are, are the most telling signs of creditworthiness.

---
## Conclusion

### Key Findings 
- ~70% of customers are less risk, ~30% are high 
- **Skilled workers** borrowed the most
- Customers with **higher credit amounts** and **longer durations** are more likely to be high risk
- **Saving accounts** and **Checking account** status strongly signal risk level

- Histograms revealed right skewed distributions for credit amount (a few very large loans)
- Box plots confirmed outliers in credit amount
- Heatmaps showed which categories within each feature carry the most risk
- Pair plots indicated partial overlap between low risk(good) and high risk(bad) customers, suggesting that the classification problem is complex and not easily separable